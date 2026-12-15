import time

from flcore.clients.clientavg import clientAVG
from flcore.servers.serverbase import Server
from utils.result_utils import print_experiment_config

try:
    from utils.wandb_utils import log_server_summary
except ImportError:
    def log_server_summary(server):
        pass


class FedAvg(Server):
    """
    Server for FedAvg:
    - Coordinates local ERM training on selected clients, sample-weighted parameter
      averaging, global model broadcast, and post-broadcast evaluation across rounds
      0..global_rounds (aligned with FedSCD, FedCDWA, and GGEUR).
    """

    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_slow_clients()
        self.set_clients(clientAVG)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating FedAvg server and clients.")

        self.Budget = []

    def train(self):
        print_experiment_config(self.args, self.times)

        for i in range(self.global_rounds + 1):
            self.current_round = i
            s_t = time.time()
            self.selected_clients = self.select_clients()

            # Client local training
            for client in self.selected_clients:
                client.train()

            # Receive updated client models, aggregate (sample-weighted FedAvg), and broadcast
            self.receive_models()
            self.aggregate_parameters()
            self.send_models()

            # Evaluate after broadcast (aligned with FedSCD, FedCDWA, and GGEUR)
            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")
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
