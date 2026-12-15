import copy
import time
import random

from flcore.clients.clientcdwa import clientCDWA
from flcore.servers.serverbase import Server
from utils.result_utils import print_experiment_config
from utils.cdwa_utils import (
    hwa_intra_class_aggregation,
    hwa_inter_class_refinement,
    server_mutual_distillation,
)

try:
    from utils.wandb_utils import log_server_summary
except ImportError:
    def log_server_summary(server):
        pass


class FedCDWA(Server):
    """
    Server for FedCDWA (Decoupled Federated Prototype Distillation with
    Hierarchical Wasserstein Aggregation):
    - Step 1: Intra-class Wasserstein Barycenter Aggregation with distribution-aware ReLU weights.
    - Step 2: Inter-class Sliced Wasserstein Refinement across top-k_s neighbors.
    - Step 3: Sample-weighted FedAvg model parameter aggregation.
    - Step 4 (t >= 2, i.e., round >= 1): Server-side Bidirectional Mutual Distillation
      refining the global classifier head over E_s steps.
    - Broadcasts updated global model and global knowledge to all clients, then evaluates.
    """

    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_slow_clients()
        self.set_clients(clientCDWA)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating FedCDWA server and clients.")

        self.Budget = []
        self.num_classes = args.num_classes

        self.ts = float(getattr(args, 'cdwa_ts', 0.7))
        self.eta_s = float(getattr(args, 'cdwa_eta_s', 0.5))
        self.lam = float(getattr(args, 'cdwa_lambda', 0.4))
        self.np_proj = int(getattr(args, 'cdwa_np', 256))
        self.es = int(getattr(args, 'cdwa_es', 10))
        self.server_lr = float(getattr(args, 'cdwa_server_lr', 0.015))
        self.zeta = float(getattr(args, 'cdwa_zeta', 0.4))
        self.eps = float(getattr(args, 'cdwa_eps', 0.2))

        raw_ks = getattr(args, 'cdwa_ks', None)
        if raw_ks is not None:
            self.ks = int(raw_ks)
        elif self.num_classes <= 10:
            self.ks = 5
        elif self.num_classes >= 100:
            self.ks = 70
        else:
            self.ks = min(70, max(5, self.num_classes // 2))

        self.global_knowledge = {}
        self.global_protos = {}
        self.uploaded_knowledge = []

    def train(self):
        print_experiment_config(self.args, self.times)

        for i in range(self.global_rounds + 1):
            self.current_round = i
            s_t = time.time()
            self.selected_clients = self.select_clients()

            # Client local training
            for client in self.selected_clients:
                client.train()

            # Receive updated models and local knowledge
            self.receive_models_and_knowledge()

            # Step 1: HWA intra-class Wasserstein barycenter aggregation
            intra_knowledge = hwa_intra_class_aggregation(
                local_knowledge_list=self.uploaded_knowledge,
                num_classes=self.num_classes,
                zeta=self.zeta,
                eps=self.eps,
                prev_knowledge=self.global_knowledge,
            )

            # Step 2: HWA inter-class Sliced Wasserstein refinement
            self.global_knowledge = hwa_inter_class_refinement(
                intra_knowledge=intra_knowledge,
                num_projections=self.np_proj,
                ks=self.ks,
                lam=self.lam,
                device=self.device,
            )

            # Step 3: Standard sample-weighted FedAvg model aggregation
            self.aggregate_parameters()

            # Step 4: Server-side bidirectional mutual distillation (t >= 2, i.e., i >= 1)
            if i >= 1:
                self.global_knowledge = server_mutual_distillation(
                    global_model=self.global_model,
                    refined_knowledge=self.global_knowledge,
                    local_knowledge_list=self.uploaded_knowledge,
                    ts=self.ts,
                    eta_s=self.eta_s,
                    server_steps=self.es,
                    server_lr=self.server_lr,
                    device=self.device,
                )

            self.global_protos = {
                c: v['mean'].detach().cpu()
                for c, v in self.global_knowledge.items()
            }

            # Broadcast global model and global knowledge to all clients
            self.send_models()
            self.send_knowledge()

            # Evaluate after broadcast (aligned with FedSCD)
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

    def send_knowledge(self):
        assert len(self.clients) > 0
        for client in self.clients:
            client.set_knowledge(self.global_knowledge)

    def receive_models_and_knowledge(self):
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
        self.uploaded_knowledge = []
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
                lk = getattr(client, 'local_knowledge', None)
                self.uploaded_knowledge.append(copy.deepcopy(lk) if lk else {})

        if tot_samples <= 0:
            raise ValueError("FedCDWA model aggregation requires at least one training sample.")
        self.uploaded_weights = [w / tot_samples for w in self.uploaded_weights]
