from src.experiments.store import ExperimentStore

SUPPORTED_METRICS = (
    "precision",
    "recall",
    "f1",
    "accuracy",
    "roc_auc",
    "average_precision"
)

THRESHOLD_METRICS = (
    "precision",
    "recall",
    "f1",
    "accuracy"
)

class ExperimentAnalytics:
    
    def __init__(self, store: ExperimentStore):
        self.store = store
        
    def compare_experiments(self, experiment_a: str, experiment_b: str) -> dict:
        
        a = self.store.get_experiment(experiment_a)
        b = self.store.get_experiment(experiment_b)
        
        if a["dataset"] != b["dataset"]:
            raise ValueError("Datasets do not match")
        if a["evaluation_split"] != b["evaluation_split"]:
            raise ValueError("Evaluation splits do not match")
        if a["positive_label"] != b["positive_label"]:
            raise ValueError("Positive labels do not match")
        
        comparison = {}
        comparison["experiment_a"] = a
        comparison["experiment_b"] = b
        comparison["metric_differences"] = {}
        
        for metric in SUPPORTED_METRICS:
            value_a = a["metrics"][metric]
            value_b = b["metrics"][metric]
            
            if value_a is None or value_b is None:
                difference = None
            else:
                difference = value_b - value_a
                
            comparison["metric_differences"][metric] = difference            
        
        return comparison
    
    
    def rank_experiments(self, metric: str, split: str="validation", top_k: int=5) -> list[dict]:
        
        if metric not in SUPPORTED_METRICS:
            raise ValueError("Metric is not supported")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if split not in ["validation", "test"]:
            raise ValueError("Invalid split")
        
        experiments = self.store.list_experiments(split)
        
        valid_experiments = [experiment for experiment in experiments
                             if experiment["metrics"][metric] is not None]
        
        sorted_experiments = sorted(valid_experiments, key=lambda x: x["metrics"][metric], reverse=True)
        
        top_experiments = sorted_experiments[:top_k]
        
        ranked_experiments = []
        
        for rank, exp in enumerate(top_experiments, start=1):
            ranked_experiments.append({
                **exp,
                "rank" : rank
            })
        
        return ranked_experiments
    
    
    def analyze_thresholds(self, experiment_id: str) -> dict:
        
        threshold_records = self.store.get_thresholds(experiment_id)
        
        if not threshold_records:
            return {
                "experiment_id": experiment_id,
                "status": "no_threshold_data"
            }
        
        evaluation_split = threshold_records[0]["evaluation_split"]
        
        analysis = {
                "experiment_id": experiment_id,
                "evaluation_split": evaluation_split,
                "status": "success",
                "threshold_count": len(threshold_records),
                "best_by_metric": {},
                "threshold_results": threshold_records
            }
        
        for metric in ["precision", "recall", "f1"]:
            best_value = max(record["metrics"][metric]
                            for record in threshold_records)
            best_thresholds = [
                {
                    "threshold" : record["threshold"],
                    "value" : best_value
                } 
                for record in threshold_records
                if record["metrics"][metric] == best_value]
            analysis["best_by_metric"][metric] = best_thresholds
            
        return analysis
    
    
    def find_threshold(self, experiment_id: str, min_precision: float=0.0, min_recall: float=0.0, optimize_metric: str="f1") -> dict:
        
        if min_precision < 0 or min_recall < 0 or min_precision > 1 or min_recall > 1:
            raise ValueError("Minimum precision and recall must be between 0 and 1")
        
        if optimize_metric not in THRESHOLD_METRICS:
            raise ValueError("Metric to be optimized is invalid")
        
        threshold_records = self.store.get_thresholds(experiment_id)
        
        if not threshold_records:
            return {
                "experiment_id": experiment_id,
                "status": "no_threshold_data"
            }
                
        filtered_records = []
        
        for record in threshold_records:
            if record["metrics"]["precision"] >= min_precision and record["metrics"]["recall"] >= min_recall:
                filtered_records.append(record)
        
        if not filtered_records:
            return {
                "experiment_id": experiment_id,
                "status": "no_feasible_threshold"
            }
        
        sorted_records = sorted(filtered_records, key=lambda x: x["metrics"][optimize_metric], reverse=True)
        
        threshold = {
            "experiment_id" : experiment_id,
            "constraints" : {
                "min_precision" : min_precision,
                "min_recall" : min_recall
            },
            "optimize_metric" : optimize_metric,
            "status" : "success",
            "best_threshold" : sorted_records[0],
            "qualifying_thresholds" : sorted_records
        }
        
        return threshold
            
 
 
if __name__ == "__main__":

    store = ExperimentStore(
        "data/experiments/experiments.json",
        "data/experiments/threshold_results.json"
    )

    analytics = ExperimentAnalytics(store)

    print("\nCOMPARISON")
    result = analytics.compare_experiments(
        "xgb_baseline", "xgb_weight_10"
    )
    print(result["metric_differences"])

    print("\nINCOMPATIBLE COMPARISON")
    try:
        analytics.compare_experiments(
            "xgb_baseline", "xgb_hour_tuned"
        )
    except ValueError as e:
        print(e)

    print("\nRANK BY RECALL")
    for exp in analytics.rank_experiments("recall"):
        print(
            exp["rank"],
            exp["experiment_id"],
            exp["metrics"]["recall"]
        )

    print("\nRANK BY F1")
    for exp in analytics.rank_experiments("f1"):
        print(
            exp["rank"],
            exp["experiment_id"],
            exp["metrics"]["f1"]
        )

    print("\nTHRESHOLD ANALYSIS")
    print(
        analytics.analyze_thresholds(
            "xgb_weight_100"
        )["best_by_metric"]
    )

    print("\nTIED THRESHOLDS")
    print(
        analytics.analyze_thresholds(
            "xgb_baseline"
        )["best_by_metric"]["f1"]
    )

    print("\nMISSING THRESHOLD DATA")
    print(analytics.analyze_thresholds("lr_weighted"))

    print("\nCONSTRAINED OPTIMIZATION")
    for min_precision in [0.8, 0.9, 0.95]:

        result = analytics.find_threshold(
            "xgb_weight_100",
            min_precision=min_precision,
            optimize_metric="recall"
        )

        print(min_precision, result["status"])

        if result["status"] == "success":
            print(result["best_threshold"]["threshold"])               
        