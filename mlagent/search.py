"""Sequential, resumable TPE search over the managed parameter bounds."""
from .planner import ExperimentPlan, _known, reading

MODELS = ["hist_gbdt", "xgboost", "lightgbm", "catboost", "extra_trees"]


class Pruned(Exception):
    def __init__(self, scores):
        self.scores = scores
        super().__init__(f"Pruned after {len(scores)} validation folds")


class OptunaPlanner:
    name = "optuna"
    patient = False   # the sampler decides what is worth trying; the limits end the search

    def start(self, seed, prof, history):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=3),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0))
        for plan in _known(prof):
            if plan.model in MODELS:
                hp = plan.hyperparams
                rounds = hp.get("max_iter", hp.get("n_estimators", 100))
                self.study.enqueue_trial({"model": plan.model, "max_depth": min(10, max(2, int(hp.get("max_depth", 6)))),
                                          "rounds": min(250, max(50, round(rounds / 25) * 25)),
                                          "learning_rate": min(.3, max(.015, hp.get("learning_rate", .1))),
                                          "balance": plan.balance if plan.balance == "weighted" else "none"},
                                         skip_if_exists=True)
        # Repeat ask/tell in order so resuming also advances the seeded sampler.
        for row in history:
            if row["stage"] == "iterate":
                asked = self.propose(prof, []).hash()
                # Another Optuna version can ask in another order. A score must not land on the wrong settings.
                self.finish(row if row.get("plan_hash", asked) == asked else {"status": "error"}, replay=True)

    def propose(self, prof, history):
        trial = self.trial = self.study.ask()
        model = trial.suggest_categorical("model", MODELS)
        hp = {"max_depth": trial.suggest_int("max_depth", 2, 10)}
        rounds = trial.suggest_int("rounds", 50, 250, step=25)
        hp["max_iter" if model == "hist_gbdt" else "n_estimators"] = rounds
        if model != "extra_trees":
            hp["learning_rate"] = trial.suggest_float("learning_rate", .015, .3, log=True)
        balance = trial.suggest_categorical("balance", ["none", "weighted"]) if prof["task"] == "classification" else "none"
        return reading(ExperimentPlan(model=model, hyperparams=hp, encode_categorical="ordinal",
                                      balance=balance, drop_columns=sorted(prof["excluded"]),
                                      rationale=f"Optuna TPE trial {trial.number + 1}"), prof)

    def finish(self, row, replay=False):
        from optuna.trial import TrialState
        for i, score in enumerate(row.get("fold_scores", [])):
            if not replay and (row["status"] == "pruned" or i < len(row["fold_scores"])-1):
                continue
            self.trial.report(sum(row["fold_scores"][:i+1])/(i+1), i)
        state = {"ok": TrialState.COMPLETE, "pruned": TrialState.PRUNED}.get(row["status"], TrialState.FAIL)
        self.study.tell(self.trial, row.get("score"), state=state)

    def check(self, scores):
        # Match persisted fold precision so replay restores identical pruning thresholds.
        scores = [round(score, 6) for score in scores]
        self.trial.report(sum(scores)/len(scores), len(scores)-1)
        if self.trial.should_prune():
            raise Pruned(scores.copy())
