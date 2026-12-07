import os 

from utils.instances import get_instances, read_instance
from utils.solver import is_valid
from utils.aco import run_aco

import numpy as np

SEEDS = [1, 2, 3, 4, 5]

def main():
    get_instances()

    with open("data/instances.txt", encoding="utf-8") as f:
        instances_list = [line.strip() for line in f if line.strip()]

    with (
        open("results_runs.csv", "w", encoding="utf-8") as runs_out,
        open("results_summary.csv", "w", encoding="utf-8") as summary_out,
    ):
        runs_out.write("instance;n;K;Q;seed;cost;iterations;time;valid\n")
        summary_out.write("instance;n;K;Q;best_cost;mean_cost;std_cost;mean_time\n")

        for rel_path in instances_list:
            instance_path = os.path.join("data", rel_path)
            name, n, L, V, Q, K, n_l, v_l, d_l, c, family, demand = read_instance(instance_path)

            costs = []
            times = []

            for seed in SEEDS:
                routes, sizes, cost, iterations, elapsed = run_aco(
                    c, family, demand, n_l, v_l, d_l, Q, K, seed=seed, time_limit=n / 5.0
                )
                valid = is_valid(routes, sizes, n, L, v_l, family, demand, Q, K)
                assert valid, f"Invalid solution on {name} (seed={seed})"

                costs.append(cost)
                times.append(elapsed)

                print(f"  seed={seed} | cost={cost} | iters={iterations} | time={elapsed:.2f}s | valid={valid}")
                runs_out.write(f"{name};{n};{K};{Q};{seed};{cost};{iterations};{elapsed:.4f};{valid}\n")
                runs_out.flush()

            best_cost = int(np.min(costs))
            mean_cost = float(np.mean(costs))
            std_cost = float(np.std(costs, ddof=1))
            mean_time = float(np.mean(times))

            print(
                f"=> {name}: best={best_cost} | mean={mean_cost:.2f} | "
                f"std={std_cost:.2f} | mean_time={mean_time:.2f}s"
            )
            summary_out.write(
                f"{name};{n};{K};{Q};{best_cost};{mean_cost:.4f};{std_cost:.4f};{mean_time:.4f}\n"
            )
            summary_out.flush()

if __name__ == "__main__":
    main()
