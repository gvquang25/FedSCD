import random
import time

from flcore.clients.clientggeur import clientGGEUR
from flcore.servers.serverbase import Server
from utils.result_utils import print_experiment_config
from utils.ggeur_utils import (
    aggregate_global_covariances,
    decompose_class_covariances,
)

try:
    from utils.wandb_utils import log_server_summary
except ImportError:
    def log_server_summary(server):
        pass


class GGEUR(Server):
    """
    Server for GGEUR (Geometric Knowledge-Guided Localized Global Distribution Alignment):
    - Collects local models and per-class (mean, full covariance, count) from selected clients.
    - Aggregates model parameters via sample-weighted FedAvg.
    - Aggregates class means and full covariances via the Law of Total Covariance
      (with optional client-guided top-threshold selection).
    - Performs symmetric eigendecomposition once per class on the server (with jitter
      and non-negative eigenvalue clamping) to produce sampling square-root factors.
    - Broadcasts global model and global geometry to all clients, then evaluates.
    """

    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_slow_clients()
        self.set_clients(clientGGEUR)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating GGEUR server and clients.")

        self.Budget = []
        self.num_classes = args.num_classes

        self.threshold = float(getattr(args, 'ggeur_threshold', 1.0))
        self.cov_eps = float(getattr(args, 'ggeur_cov_eps', 1e-6))
        self.eig_scale = float(getattr(args, 'ggeur_eig_scale', 1.0))

        self.global_geometry = {}
        self.global_protos = {}
        self.uploaded_moments = []

    def train(self):
        print_experiment_config(self.args, self.times)

        for i in range(self.global_rounds + 1):
            self.current_round = i
            s_t = time.time()
            self.selected_clients = self.select_clients()

            # Client local training
            for client in self.selected_clients:
                client.train()

            # Receive updated models and local class moments
            self.receive_models_and_moments()

            # Aggregate model parameters via FedAvg
            self.aggregate_parameters()

            # Aggregate class covariances and compute PSD eigendecomposition factors
            pooled_moments = aggregate_global_covariances(
                local_moments_list=self.uploaded_moments,
                num_classes=self.num_classes,
                threshold=self.threshold,
            )
            self.global_geometry = decompose_class_covariances(
                pooled_moments=pooled_moments,
                prev_geometry=self.global_geometry,
                cov_eps=self.cov_eps,
                eig_scale=self.eig_scale,
                device=self.device,
            )
            self.global_protos = {
                c: v['mean'].detach().cpu()
                for c, v in self.global_geometry.items()
            }

            # Broadcast global model and global class geometry to all clients
            self.send_models()
            self.send_geometry()

            # Evaluate after broadcast (aligned with FedSCD and FedCDWA)
            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate models")
                self.evaluate()

            self.Budget.append(time.time() - s_t)
            print('-' * 50, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        if self.global_rounds % self.eval_gap != 0:
            self.current_round = self.global_rounds
            print(f"\n-------------Final Evaluation at Round: {self.global_rounds}-------------")
            self.evaluate()

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        if len(self.Budget) > 1:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))
        elif len(self.Budget) == 1:
            print(self.Budget[0])

        log_server_summary(self)
        self.save_results()

    def send_geometry(self):
        assert len(self.clients) > 0
        for client in self.clients:
            client.set_geometry(self.global_geometry)

    def receive_models_and_moments(self):
        assert len(self.selected_clients) > 0

        if self.client_drop_rate > 0:
            active_clients = random.sample(
                self.selected_clients,
                max(1, int((1 - self.client_drop_rate) * self.current_num_join_clients)),
            )
        else:
            active_clients = list(self.selected_clients)

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        self.uploaded_moments = []
        tot_samples = 0

        for client in active_clients:
            try:
                client_time_cost = (
                    client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds']
                    + client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
                )
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model)
                lm = getattr(client, 'local_moments', None)
                self.uploaded_moments.append(lm if lm else {})

        if tot_samples <= 0:
            raise ValueError("GGEUR model aggregation requires at least one training sample.")
        self.uploaded_weights = [w / tot_samples for w in self.uploaded_weights]
