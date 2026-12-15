import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from flcore.clients.clientscd import clientSCD
from flcore.servers.serverscd import FedSCD


class ModelAggregationTest(unittest.TestCase):
    def test_weighted_model_and_class_statistics_before_evaluation(self):
        for algorithm in ("FedSCD", "FedSCD-Avg"):
            with self.subTest(algorithm=algorithm):
                self.check_rounds(algorithm)

    def check_rounds(self, algorithm):
        args = SimpleNamespace(
            algorithm=algorithm, dataset="synthetic", device="cpu", num_classes=2,
            model=nn.Sequential(), num_clients=3,
            join_ratio=2/3, random_join_ratio=False, global_rounds=1, local_epochs=1,
            batch_size=2, local_learning_rate=0.01, time_select=False, goal="test",
            time_threthold=100, save_folder_name="", auto_break=False, eval_gap=1,
            client_drop_rate=0, train_slow_rate=0, send_slow_rate=0, dlg_eval=False,
            dlg_gap=1, batch_num_per_client=1, num_new_clients=0, fine_tuning_epoch=0,
            noniid=False, balance=False, alpha_dirich=0.5, privacy=False, dp_sigma=0,
            learning_rate_decay=False, learning_rate_decay_gamma=0.99,
        )
        args.model.add_module("base", nn.Linear(1, 2))
        args.model.add_module("head", nn.Linear(2, 2))
        sizes = (10, 30, 50)
        values = (2.0, 6.0, 99.0)
        class_counts = (4, 2, 50)
        with patch("flcore.servers.serverbase.read_client_data",
                   side_effect=lambda dataset, idx, *a, **kw: range(sizes[idx])):
            server = FedSCD(args, 0)
        for client in server.clients:
            for param in client.model.parameters():
                param.data.fill_(values[client.id])

        def expected_value(client):
            return 5.0 if algorithm == "FedSCD-Avg" else values[client.id]

        def check_parameters(client):
            for param in client.model.parameters():
                torch.testing.assert_close(param, torch.full_like(param, expected_value(client)))

        def local_update(client):
            if server.current_round == 1:
                check_parameters(client)
                torch.testing.assert_close(client.global_prototypes[0], torch.tensor([4.0]))
            client.local_stats = {0: dict(mean=torch.tensor([3.0 + 3 * client.id]),
                                          std=torch.tensor([1.0]), count=class_counts[client.id])}

        def check_broadcast():
            self.assertEqual(server.uploaded_ids, [0, 1])
            self.assertEqual(server.global_stats[0]["count"], 6)
            for client in server.clients:
                check_parameters(client)
                torch.testing.assert_close(client.global_prototypes[0], torch.tensor([4.0]))
                torch.testing.assert_close(client.global_stds[0], torch.tensor([3.0]).sqrt())
            if algorithm == "FedSCD-Avg":
                for param in server.global_model.parameters():
                    torch.testing.assert_close(param, torch.full_like(param, 5.0))
            server.rs_test_acc.append(0.0)  # train() expects a metric after evaluate().

        with (patch.object(server, "select_clients", return_value=server.clients[:2]),
              patch.object(clientSCD, "train", local_update),
              patch.object(server, "evaluate", side_effect=check_broadcast) as evaluate,
              patch.object(server, "save_results"),
              patch("flcore.servers.serverscd.print_experiment_config")):
            server.train()
        self.assertEqual(evaluate.call_count, 2)
