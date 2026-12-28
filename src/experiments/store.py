import json
from collections import defaultdict

class ExperimentStore:
    
    def __init__(self, experiments_path, thresholds_path):
        
        self.experiments = {}
        self.thresholds = defaultdict(list)
        with open(experiments_path, "r", encoding="utf-8") as file:
            records = json.load(file)
        for record in records:
            self.experiments[record["experiment_id"]] = record
        with open(thresholds_path, "r", encoding="utf-8") as file:
            records = json.load(file)
        for record in records:
            self.thresholds[record["experiment_id"]].append(record)
        
    
    def list_experiments(self, split: str | None = None) -> list[dict]:
        if not split:
            experiments = list(self.experiments.values())
        else:
            experiments = [experiment for experiment in self.experiments.values()
                        if experiment["evaluation_split"] == split]
        return experiments
        
        
    def get_experiment(self, experiment_id: str) -> dict:
        if experiment_id not in self.experiments:
            raise ValueError("Experiment ID not found")
        return self.experiments[experiment_id]
    
    
    def get_thresholds(self, experiment_id: str) -> list[dict]:
        self.get_experiment(experiment_id)
        
        records = self.thresholds.get(experiment_id, [])
        return sorted(records, key=lambda x: x["threshold"])
    
if __name__ == "__main__":

    store = ExperimentStore(
        "data/experiments/experiments.json",
        "data/experiments/threshold_results.json"
    )

    print(len(store.list_experiments()))
    print(len(store.list_experiments("validation")))
    print(len(store.list_experiments("test")))

    print(len(store.get_thresholds("lr_baseline")))
    print(len(store.get_thresholds("xgb_baseline")))
    print(len(store.get_thresholds("xgb_weight_100")))
    print(len(store.get_thresholds("lr_weighted")))

    print(store.get_experiment("xgb_hour_tuned")["metrics"])