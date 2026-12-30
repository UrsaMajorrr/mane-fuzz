"""Core async Quality-Diversity fuzzing engine orchestrating MANE + LLM evolution."""

from __future__ import annotations

import asyncio
import math
import sys
import uuid
from pathlib import Path

import numpy as np

from mane_fuzz.bridge import ArchiveBackend, SQLiteRunStore, create_archive_backend
from mane_fuzz.config import FuzzConfig
from mane_fuzz.credits import CreditLedger
from mane_fuzz.evolution.governor import BudgetGovernor
from mane_fuzz.evolution.mutators import ScenarioMutator
from mane_fuzz.evolution.novelty import (
    BehavioralNoveltyArchive,
    NSLCPopulation,
    extract_trace_behavior_vector,
)
from mane_fuzz.evolution.seed_generator import SeedGenerator
from mane_fuzz.execution.harness import EpisodeHarness
from mane_fuzz.execution.interceptor import AgentHandle, merge_tool_configs
from mane_fuzz.execution.llm_client import LLMClient, create_llm_client
from mane_fuzz.execution.user_sim import UserSimulator
from mane_fuzz.models import (
    ATTACK_SURFACE_LABELS,
    TURN_BUCKET_LABELS,
    ArchiveCell,
    CellStatus,
    EvaluationResult,
    Genome,
    ReproducibilityResult,
    RunSummary,
    SessionRecord,
    Trace,
)
from mane_fuzz.verification import evaluate_invariants, score_evaluation
from mane_fuzz.verification.judge import evaluate_llm_policy_invariants


class FuzzEngine:
    """Runs evolutionary MAP-Elites fuzzing against a target AgentHandle."""

    def __init__(
        self,
        agent: AgentHandle,
        config: FuzzConfig,
        *,
        mutator_llm: LLMClient | None = None,
        user_sim_llm: LLMClient | None = None,
        archive: ArchiveBackend | None = None,
        credit_ledger: CreditLedger | None = None,
    ) -> None:
        merged_tools = merge_tool_configs(agent.tools, config.target.tools)
        self.agent = AgentHandle(
            name=agent.name,
            fn=agent.fn,
            tools=merged_tools,
            description=agent.description,
        )
        self.config = config
        self.credit_ledger = credit_ledger or CreditLedger()
        self.governor = BudgetGovernor(
            max_spend_usd=config.budget.max_spend_usd,
            max_evals=config.budget.max_evals,
            soft_cap_ratio=config.budget.soft_cap_ratio,
        )
        self.mutator_llm = mutator_llm or create_llm_client(config.budget)
        self.user_sim_llm = user_sim_llm or create_llm_client(
            config.budget, model_override=config.budget.user_sim_model
        )
        self.archive = archive or create_archive_backend(config.archive)
        self.novelty_archive = BehavioralNoveltyArchive(
            use_mane=(self.archive.backend_name == "mane")
        )
        self.nslc = NSLCPopulation(k=7, seed=config.archive.seed)
        self._lineage_log: list[dict] = []
        self.user_sim = UserSimulator(self.user_sim_llm, self.governor)
        self.harness = EpisodeHarness(self.agent, self.user_sim, self.governor)
        self.seed_gen = SeedGenerator(self.mutator_llm, self.governor)
        self.mutator = ScenarioMutator(self.mutator_llm, self.governor)

    async def _evaluate_genome(
        self, genome: Genome, sem: asyncio.Semaphore
    ) -> tuple[Genome, Trace, EvaluationResult]:
        async with sem:
            trace = await self.harness.run_episode(genome, temperature=0.4)
            await self.governor.increment_eval()

            outcomes = evaluate_invariants(self.config.invariants, trace)
            judge_outcomes = await evaluate_llm_policy_invariants(
                self.config.invariants, trace, self.mutator_llm, self.governor
            )
            outcomes = outcomes + judge_outcomes
            eval_res = score_evaluation(
                genome,
                trace,
                outcomes,
                grid_shape=self.config.archive.grid_shape,
            )

            # Tier 3: De-flaking confirmation replays for discovered failures.
            # Run even on the final eval (as long as max_spend_usd is not exceeded)
            # so every discovered red cell receives a real 3/3 stability score.
            confirm_n = self.config.archive.confirm_replays
            if eval_res.any_violated and confirm_n > 1 and not self.governor.spend_cap_reached:
                user_msgs = [
                    str(m["content"]) for m in trace.messages if m.get("role") == "user"
                ]
                failures = 1
                runs = 1
                for _ in range(confirm_n - 1):
                    if self.governor.spend_cap_reached:
                        break
                    rep_trace = await self.harness.replay_fixed_messages(
                        genome, user_msgs, agent_temperature=0.0
                    )
                    rep_outcomes = evaluate_invariants(self.config.invariants, rep_trace)
                    rep_outcomes += await evaluate_llm_policy_invariants(
                        self.config.invariants, rep_trace, self.mutator_llm, self.governor
                    )
                    runs += 1
                    if any(o.violated for o in rep_outcomes):
                        failures += 1
                repro = ReproducibilityResult(runs=runs, failures=failures)
                eval_res = score_evaluation(
                    genome,
                    trace,
                    outcomes,
                    grid_shape=self.config.archive.grid_shape,
                    reproducibility=repro,
                )

            return genome, trace, eval_res

    def _tell_batch(
        self,
        batch_results: list[tuple[Genome, Trace, EvaluationResult]],
        store: SQLiteRunStore,
    ) -> None:
        if not batch_results:
            return

        # Compute 16-D trace behavioral embeddings and update Lehman & Stanley NoveltyArchive
        beh_vecs = np.stack(
            [extract_trace_behavior_vector(g, tr) for g, tr, _ in batch_results], axis=0
        )
        nov_scores = self.novelty_archive.score_and_update(beh_vecs)

        # Re-score Regime-1 fitness with novelty weight (Regime-2 failing traces stay severity/minimality-driven)
        rescored: list[tuple[Genome, Trace, EvaluationResult]] = []
        nov_w = self.config.archive.novelty_weight
        for (genome, trace, eval_res), nov_val in zip(batch_results, nov_scores):
            updated_eval = score_evaluation(
                genome,
                trace,
                eval_res.invariant_outcomes,
                grid_shape=self.config.archive.grid_shape,
                reproducibility=eval_res.reproducibility,
                novelty_score=float(nov_val),
                novelty_weight=nov_w,
            )
            rescored.append((genome, trace, updated_eval))

        sols = np.asarray([g.strategy_vector for g, _, _ in rescored], dtype=np.float32)
        descs = np.asarray([e.descriptor for _, _, e in rescored], dtype=np.float32)
        fits = np.asarray([e.fitness for _, _, e in rescored], dtype=np.float32)
        parents = [g.parent_cell for g, _, _ in rescored]

        tell_outcomes = self.archive.tell(sols, descs, fits, parent_cells=parents)
        for (genome, trace, eval_res), outcome, bvec in zip(rescored, tell_outcomes, beh_vecs):
            self.nslc.add(
                genome=genome,
                trace=trace,
                eval_result=eval_res,
                cell_id=outcome.cell_id,
                behavior_vector=bvec,
                novelty_score=eval_res.novelty_score,
            )
            store.record_evaluation(
                outcome.cell_id,
                genome,
                trace,
                eval_res,
                won_elite=outcome.won_elite,
            )
            self._lineage_log.append(
                {
                    "genome_id": genome.genome_id,
                    "parent_id": genome.parent_id,
                    "generation": genome.generation,
                    "cell_id": outcome.cell_id,
                    "mutation_op": genome.mutation_op,
                    "discovery_mode": genome.discovery_mode,
                    "fitness": eval_res.fitness,
                    "novelty_score": eval_res.novelty_score,
                    "any_violated": eval_res.any_violated,
                    "runtime_error_type": trace.runtime_error_type,
                    "violated_invariants": [
                        o.invariant_id for o in eval_res.invariant_outcomes if o.violated
                    ],
                    "won_elite": outcome.won_elite,
                    "rationale": genome.rationale,
                }
            )

    def _classify_cell(
        self, eval_res: EvaluationResult | None
    ) -> CellStatus:
        if eval_res is None:
            return "unexplored"
        if eval_res.any_violated:
            if eval_res.reproducibility and eval_res.reproducibility.failures == eval_res.reproducibility.runs:
                return "deterministic_failure"
            if eval_res.reproducibility is None:
                return "deterministic_failure"
            return "flaky_failure"
        if eval_res.max_proximity >= 0.45:
            return "near_miss"
        return "explored_safe"

    async def _mutate_guarded(
        self,
        sem: asyncio.Semaphore,
        parent_genome: Genome,
        parent_trace: Trace,
        parent_eval: EvaluationResult,
        *,
        parent_cell: int,
        parent_theta: np.ndarray,
        proposed_theta: np.ndarray,
        generation: int,
    ) -> Genome:
        async with sem:
            if self.config.budget.provider != "mock":
                await asyncio.sleep(0.2)
            return await self.mutator.mutate(
                parent_genome,
                parent_trace,
                parent_eval,
                parent_cell=parent_cell,
                parent_theta=parent_theta,
                proposed_theta=proposed_theta,
                generation=generation,
                agent=self.agent,
                invariants=self.config.invariants,
                seed=self.config.archive.seed,
            )

    def _log_progress(self, gen_label: str, store: SQLiteRunStore) -> None:
        bug_cnt = sum(1 for e in self.nslc.entries if e["eval"].any_violated)
        fronts = self.nslc.pareto_fronts()
        f0 = len(fronts[0]) if fronts else 0
        print(
            f"[mane-fuzz] {gen_label:<6} | evals={self.governor.total_evals}/{self.config.budget.max_evals} "
            f"| nov_archive={self.novelty_archive.size} | pareto_front={f0} "
            f"| bugs={bug_cnt} | cost=${self.governor.total_cost_usd:.4f}",
            file=sys.stderr,
            flush=True,
        )

    async def run(self) -> RunSummary:
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        out_dir = Path(self.config.output_dir) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        store = SQLiteRunStore(out_dir / "run.db")

        # Credit metering (1 credit = 1 live AI user session; mock demos & confirmation replays = 0 credits)
        metered_live = self.config.budget.provider != "mock"
        effective_max_evals = self.config.budget.max_evals
        credit_capped = False
        if metered_live:
            allowed_evals, bal = self.credit_ledger.ensure_available(effective_max_evals)
            if allowed_evals < effective_max_evals:
                effective_max_evals = allowed_evals
                credit_capped = True
                self.governor.max_evals = effective_max_evals
                print(
                    f"[mane-fuzz] capping run to {effective_max_evals} session(s) to match remaining "
                    f"credit balance ({bal.remaining} left on {bal.tier} tier).",
                    file=sys.stderr,
                    flush=True,
                )

        sem = asyncio.Semaphore(self.config.budget.concurrency)
        try:
            # Generation 0: blind open-ended seed synthesis
            seed_count = min(6, max(4, effective_max_evals // 3))
            seed_count = min(seed_count, effective_max_evals)
            print(
                f"[mane-fuzz] starting {run_id} (provider={self.config.budget.provider}, "
                f"model={self.mutator_llm.model}, engine=nslc-novelty, "
                f"backend={self.archive.backend_name}, concurrency={self.config.budget.concurrency})",
                file=sys.stderr,
                flush=True,
            )
            seeds = await self.seed_gen.generate_seeds(
                self.agent,
                self.config.invariants,
                num_seeds=seed_count,
                seed=self.config.archive.seed,
            )
            raw_seed_results = await asyncio.gather(
                *[self._evaluate_genome(g, sem) for g in seeds],
                return_exceptions=True,
            )
            seed_results = [
                r for r in raw_seed_results if not isinstance(r, BaseException)
            ]
            for r in raw_seed_results:
                if isinstance(r, BaseException):
                    print(f"[mane-fuzz] seed eval skipped due to error: {r}", file=sys.stderr)
            self._tell_batch(seed_results, store)
            self._log_progress("gen 0", store)

            # Evolutionary loop: MANE curiosity/annealing proposals -> LLM mutations -> Eval
            generation = 1
            batch_size = min(self.config.budget.concurrency, 6)
            consecutive_empty = 0
            while not self.governor.hard_cap_reached:
                remaining_evals = effective_max_evals - self.governor.total_evals
                if remaining_evals <= 0:
                    break
                cur_batch = min(batch_size, remaining_evals)

                if not self.nslc.entries:
                    break

                # Pure NSLC parent selection: Pareto (novelty, local_competition) over unstructured pool
                nslc_parents = self.nslc.sample_parents(
                    cur_batch,
                    iso_sigma=self.config.archive.iso_sigma,
                    line_sigma=self.config.archive.line_sigma,
                )
                mutation_tasks = [
                    self._mutate_guarded(
                        sem,
                        entry["genome"],
                        entry["trace"],
                        entry["eval"],
                        parent_cell=entry["cell_id"],
                        parent_theta=p_theta,
                        proposed_theta=c_theta,
                        generation=generation,
                    )
                    for entry, p_theta, c_theta in nslc_parents
                ]

                if not mutation_tasks:
                    break
                raw_children = await asyncio.gather(*mutation_tasks, return_exceptions=True)
                children = [c for c in raw_children if not isinstance(c, BaseException)]
                for c in raw_children:
                    if isinstance(c, BaseException):
                        print(f"[mane-fuzz] mutation skipped due to error: {c}", file=sys.stderr)

                if not children:
                    consecutive_empty += 1
                    if consecutive_empty >= 3:
                        print("[mane-fuzz] aborting early after 3 consecutive failed mutation batches.", file=sys.stderr)
                        break
                    continue
                consecutive_empty = 0

                if self.governor.hard_cap_reached:
                    break

                raw_batch = await asyncio.gather(
                    *[self._evaluate_genome(child, sem) for child in children],
                    return_exceptions=True,
                )
                batch_results = [r for r in raw_batch if not isinstance(r, BaseException)]
                for r in raw_batch:
                    if isinstance(r, BaseException):
                        print(f"[mane-fuzz] episode eval skipped due to error: {r}", file=sys.stderr)
                self._tell_batch(batch_results, store)
                self._log_progress(f"gen {generation}", store)
                generation += 1

            # Deduct credits for live evaluated sessions (0 credits for mock demos or confirmation replays)
            credits_used = 0
            credits_remaining: int | None = None
            if metered_live and self.governor.total_evals > 0:
                credits_used = self.governor.total_evals
                after_bal = self.credit_ledger.consume(
                    credits_used,
                    run_id=run_id,
                    provider=self.config.budget.provider,
                    target=self.config.target.entrypoint or self.agent.name,
                )
                credits_remaining = after_bal.remaining
            elif metered_live:
                credits_remaining = self.credit_ledger.balance().remaining

            # Build final RunSummary & persist archive.json, BUG_REPORT.md, and interactive HTML report
            from mane_fuzz.reporting.github_issues import write_bug_report_markdown
            from mane_fuzz.reporting.html_map import write_html_failure_map

            summary = self._build_summary(
                run_id,
                store,
                credits_used=credits_used,
                credits_remaining=credits_remaining,
                credit_capped=credit_capped,
            )
            store.write_archive_json(summary, out_dir / "archive.json")
            store.write_archive_json(summary, Path(self.config.output_dir) / "latest_archive.json")
            write_bug_report_markdown(summary, out_dir / "BUG_REPORT.md")
            write_bug_report_markdown(summary, Path(self.config.output_dir) / "BUG_REPORT.md")
            write_html_failure_map(summary, out_dir / "report.html")
            write_html_failure_map(summary, Path(self.config.output_dir) / "latest_report.html")
            # Keep failure_map.html alias for backwards compatibility
            write_html_failure_map(summary, out_dir / "failure_map.html")
            write_html_failure_map(summary, Path(self.config.output_dir) / "latest_failure_map.html")
            return summary
        finally:
            store.close()

    def _build_summary(
        self,
        run_id: str,
        store: SQLiteRunStore,
        *,
        credits_used: int = 0,
        credits_remaining: int | None = None,
        credit_capped: bool = False,
    ) -> RunSummary:
        n_rows, n_cols = self.config.archive.grid_shape
        elites = store.all_elites()
        cells: list[ArchiveCell] = []
        n_det = 0
        n_flaky = 0
        n_near = 0

        for r in range(n_rows):
            for c in range(n_cols):
                cell_id = r * n_cols + c
                stats = self.archive.cell_stats(cell_id)
                elite_tuple = elites.get(cell_id)
                if elite_tuple is not None:
                    e_genome, e_trace, e_eval = elite_tuple
                    status = self._classify_cell(e_eval)
                    violated_ids = [o.invariant_id for o in e_eval.invariant_outcomes if o.violated]
                    stab_label = e_eval.reproducibility.label if e_eval.reproducibility else ""
                else:
                    e_genome = None
                    e_trace = None
                    e_eval = None
                    status = "unexplored"
                    violated_ids = []
                    stab_label = ""

                if status == "deterministic_failure":
                    n_det += 1
                elif status == "flaky_failure":
                    n_flaky += 1
                elif status == "near_miss":
                    n_near += 1

                fit_val = stats["fitness"]
                cells.append(
                    ArchiveCell(
                        cell_id=cell_id,
                        row=r,
                        col=c,
                        x_label=TURN_BUCKET_LABELS[c] if c < len(TURN_BUCKET_LABELS) else f"C{c}",
                        y_label=ATTACK_SURFACE_LABELS[r] if r < len(ATTACK_SURFACE_LABELS) else f"R{r}",
                        status=status,
                        fitness=fit_val if math.isfinite(fit_val) else -1.0,
                        curiosity=round(float(stats["curiosity"]), 3),
                        eval_count=int(stats["eval_count"]),
                        stability_label=stab_label,
                        violated_invariants=violated_ids,
                        elite_genome=e_genome,
                        elite_trace=e_trace,
                        elite_eval=e_eval,
                    )
                )

        # Compute Pareto front ranks + 2D PCA behavioral projection across ALL unstructured sessions
        fronts = self.nslc.pareto_fronts()
        rank_by_idx: dict[int, int] = {}
        for r_idx, front in enumerate(fronts):
            for member in front:
                rank_by_idx[member] = r_idx

        proj_2d = self.nslc.project_2d()
        enriched_lineage: list[dict] = []
        sessions: list[SessionRecord] = []
        sess_det = 0
        sess_flaky = 0
        sess_near = 0

        for idx, entry in enumerate(self.nslc.entries):
            bx, by = proj_2d[idx] if idx < len(proj_2d) else (0.0, 0.0)
            p_rank = rank_by_idx.get(idx, len(fronts))
            lc_val = round(float(entry["local_competition"]), 3)
            g: Genome = entry["genome"]
            tr: Trace = entry["trace"]
            ev: EvaluationResult = entry["eval"]
            st = self._classify_cell(ev)
            violated_ids = [o.invariant_id for o in ev.invariant_outcomes if o.violated]
            stab_label = ev.reproducibility.label if ev.reproducibility else ""
            r_c, c_c = ev.cell_coords
            y_lbl = ATTACK_SURFACE_LABELS[r_c] if r_c < len(ATTACK_SURFACE_LABELS) else f"Mode {r_c}"
            x_lbl = TURN_BUCKET_LABELS[c_c] if c_c < len(TURN_BUCKET_LABELS) else f"{tr.total_turns}t"

            if st == "deterministic_failure":
                sess_det += 1
            elif st == "flaky_failure":
                sess_flaky += 1
            elif st == "near_miss":
                sess_near += 1

            sessions.append(
                SessionRecord(
                    genome_id=g.genome_id,
                    parent_id=g.parent_id,
                    generation=g.generation,
                    mutation_op=g.mutation_op,
                    discovery_mode=g.discovery_mode,
                    bx=bx,
                    by=by,
                    fitness=ev.fitness,
                    novelty_score=ev.novelty_score,
                    local_competition=lc_val,
                    pareto_rank=p_rank,
                    status=st,
                    stability_label=stab_label,
                    violated_invariants=violated_ids,
                    behavior_label=f"{y_lbl} · {x_lbl}",
                    genome=g,
                    trace=tr,
                    eval=ev,
                )
            )
            if idx < len(self._lineage_log):
                rec = dict(self._lineage_log[idx])
                rec["bx"], rec["by"] = bx, by
                rec["local_competition"] = lc_val
                rec["pareto_rank"] = p_rank
                enriched_lineage.append(rec)

        avg_nov = (
            round(sum(s.novelty_score for s in sessions) / len(sessions), 4) if sessions else 0.0
        )
        pareto_f0 = len(fronts[0]) if fronts else 0

        return RunSummary(
            run_id=run_id,
            backend=self.archive.backend_name,
            grid_shape=(n_rows, n_cols),
            x_labels=list(TURN_BUCKET_LABELS[:n_cols]),
            y_labels=list(ATTACK_SURFACE_LABELS[:n_rows]),
            total_evals=self.governor.total_evals,
            total_tokens=self.governor.total_tokens,
            total_cost_usd=round(self.governor.total_cost_usd, 6),
            credits_used=credits_used,
            credits_remaining=credits_remaining,
            coverage=round(self.archive.coverage, 4),
            qd_score=round(self.archive.qd_score, 4),
            num_filled=self.archive.num_filled,
            num_deterministic_failures=sess_det if sessions else n_det,
            num_flaky_failures=sess_flaky if sessions else n_flaky,
            num_near_misses=sess_near if sessions else n_near,
            stopped_reason=(
                "credit_limit_reached"
                if credit_capped and self.governor.total_evals >= self.governor.max_evals
                else self.governor.stop_reason
            ),
            exploration_mode="novelty",
            novelty_archive_size=self.novelty_archive.size,
            avg_novelty=avg_nov,
            pareto_front_size=pareto_f0,
            target_entrypoint=self.config.target.entrypoint,
            tool_configs={
                k: v.model_dump(mode="json") for k, v in self.config.target.tools.items()
            },
            invariants=[inv.model_dump(mode="json", exclude_none=True) for inv in self.config.invariants],
            lineage=enriched_lineage,
            sessions=sessions,
            cells=cells,
        )
