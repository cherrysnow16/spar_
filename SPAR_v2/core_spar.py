"""
Core functions of SPAR v2 (most-recent-subgoal graph on top of GraphGPO).

Per training batch:
  1. annotate_spar_beliefs: every trajectory asks the policy model itself (one batched, JSON-constrained call)
     for up to 5 subgoals and the step achieving each; the steps become subgoal labels
       text       - subgoal strings of a uid-group merged by MinHash LSH
       action     - (ALFWorld) label from the action at the step: "heat mug 1 with microwave 1" -> "heat mug"
                    (SciWorld) the action itself, e.g. "move metal pot to stove"; navigation/observation -> none
       action_lsh - (WebShop) action with its argument; search queries of a uid-group merged by LSH
     belief at state j = label of the most recently achieved subgoal before j (action o -> visible from state o+1)
  2. compute_graphgpo_step_returns: GraphGPO graph whose nodes are (graph_obs, belief), shortest-path returns
  3. compute_spar_outcome_advantage: step advantage (groups by anchor_obs) + episode advantage
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from typing import List

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask


def to_hashable(x):
    """Convert an object into a hashable type (used for clustering/grouping)."""
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")


# ---------------------------------------------------------- #
# ------------------- Subgoal annotation ------------------- #
# ---------------------------------------------------------- #
_NAV_RULES = {
    "alfworld": '- Ignore low-level navigation actions (e.g. "go to", "look", "open", "inventory").',
    "webshop": '- Ignore page navigation actions (e.g. "next >", "< prev", "back to search", "description", "features", "reviews").',
    "sciworld": '- Ignore navigation and observation actions (e.g. "go to", "teleport to", "look around", "look at", "inventory", "wait").',
}
_SUBGOAL_RULES = """Subgoal rules:
- Each subgoal must be a short phrase (at most 5 words).
- Subgoals must be mutually exclusive and collectively exhaustive.
{nav}
- Focus only on subgoals that directly advance the task goal.
- Output at most 5 subgoals.
- Order them in the order they must occur to complete the task.
- The final subgoal must correspond to task completion."""
_STEP_RULES = """Step assignment rules:
- The step number must be the exact "Step N" number from the trajectory it refers to.
- A subgoal is achieved only when the action at that step directly and completely fulfills it — not a preparatory or partial action.
- If multiple steps could qualify, use the earliest one.
- If a subgoal was never achieved, use null."""
_EXAMPLES = {
    "alfworld": '{"reasoning": "...", "subgoals": [{"subgoal": "heat the mug", "step": 7}, {"subgoal": "put mug in cabinet", "step": null}]}',
    "webshop": '{"reasoning": "...", "subgoals": [{"subgoal": "search for the product", "step": 0}, {"subgoal": "select the size", "step": null}]}',
    "sciworld": '{"reasoning": "...", "subgoals": [{"subgoal": "focus on the water", "step": 4}, {"subgoal": "heat water on stove", "step": null}]}',
}
_INT_OR_NULL = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
SUBGOAL_SCHEMA = {"type": "object", "properties": {
    # cap so a looping reasoning field is closed by the grammar instead of truncated at max_tokens
    "reasoning": {"type": "string", "maxLength": 1000},
    "subgoals": {"type": "array", "maxItems": 5, "items": {"type": "object", "properties": {
        "subgoal": {"type": "string"}, "step": _INT_OR_NULL}, "required": ["subgoal", "step"]}}},
    "required": ["reasoning", "subgoals"]}


def subgoal_prompt(task: str, actions: list[str], won: bool, env: str) -> str:
    steps = "\n".join(f"Step {i}: {a}" for i, a in enumerate(actions))
    outcome = "SUCCESSFULLY completed" if won else "FAILED to complete"
    return (f"You are analyzing a trajectory of a goal-directed task.\n\nYour task is: {task}\n\n"
            f"Below is the full trajectory:\n{steps}\n\nThis trajectory {outcome} the task.\n\n"
            "Your job is to:\n(1) propose a minimal ordered list of high-level subgoals that decompose the task, AND\n"
            "(2) identify the step at which each proposed subgoal is first achieved in THIS trajectory.\n\n"
            f"{_SUBGOAL_RULES.format(nav=_NAV_RULES[env])}\n\n{_STEP_RULES}\n\n"
            "Respond with a single JSON object. Put your step-by-step reasoning in the \"reasoning\" field first, "
            f"then the answer fields, shaped like this example:\n{_EXAMPLES[env]}\n"
            "Use null for a subgoal that was never achieved.")


_LLM_TIMING = {"time_s": 0.0, "calls": 0, "prompts": 0}


def run_llm_batch(prompts: list[str], tokenizer, actor_rollout_wg, config, max_tokens: int,
                  json_schema: dict | None = None) -> list[str]:
    """Greedy generation with the actor's rollout engine (per-call max_tokens / JSON schema)."""
    t0 = time.time()
    rows = []
    for prompt in prompts:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                             tokenize=False)
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=text, tokenizer=tokenizer, max_length=config.data.max_prompt_length,
            pad_token_id=tokenizer.pad_token_id, left_pad=True, truncation=config.data.truncation)
        raw_prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(raw_prompt_ids) > config.data.max_prompt_length:
            if config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-config.data.max_prompt_length:]
            else:
                raw_prompt_ids = raw_prompt_ids[:config.data.max_prompt_length]
        rows.append({"input_ids": input_ids[0], "attention_mask": attention_mask[0],
                     "position_ids": compute_position_id_with_mask(attention_mask)[0],
                     "raw_prompt_ids": np.array(raw_prompt_ids, dtype=object)})
    batch = DataProto.from_single_dict(data=collate_fn(rows), meta_info={
        "do_sample": False, "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
        "max_tokens": int(max_tokens), "json_schema": json_schema})
    padded, pad_size = pad_dataproto_to_divisor(batch, actor_rollout_wg.world_size)
    output = unpad_dataproto(actor_rollout_wg.generate_sequences(padded), pad_size=pad_size)
    responses = tokenizer.batch_decode(output.batch["responses"], skip_special_tokens=True)
    dt = time.time() - t0
    _LLM_TIMING["time_s"] += dt
    _LLM_TIMING["calls"] += 1
    _LLM_TIMING["prompts"] += len(prompts)
    print(f"[SPAR TIMING] generate_sequences call: {dt:.2f}s for {len(prompts)} prompts")
    return responses


def _parse_subgoals(resp: str, n_actions: int):
    """-> [(subgoal text, cleaned step or None)], or None when the response is not valid JSON."""
    try:
        items = json.loads(resp)["subgoals"]
    except Exception:
        return None
    out = []
    for x in items:
        text, st = str(x.get("subgoal", "")).strip(), x.get("step")
        if text:
            out.append((text, st if isinstance(st, int) and 0 <= st < n_actions else None))
    return out


def _dump_subgoal_records(records: list[dict]) -> None:
    """Append response records when SPAR_SUBGOAL_DUMP_DIR is set (diagnostics only)."""
    d = os.environ.get("SPAR_SUBGOAL_DUMP_DIR")
    if not d or not records:
        return
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "subgoal_records.jsonl"), "a") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


# --------------- MinHash LSH over subgoal strings --------------- #
# normalize -> word unigram + char 3-gram shingles -> banded MinHash candidates -> exact Jaccard >= threshold
# -> union-find; canonical = lexicographically smallest member (deterministic, input-order independent)
_STOPWORDS = frozenset({
    "a", "an", "the", "in", "on", "into", "onto", "to", "of", "with", "from",
    "at", "for", "and", "it", "its", "inside", "up", "your", "you",
})
_P = (1 << 61) - 1


def _normalize_subgoal(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    words = [w for w in text.split() if not w.isdigit() and w not in _STOPWORDS]
    return " ".join(words) if words else " ".join(text.split())


def _shingles(norm: str) -> set[str]:
    s = {"w:" + w for w in norm.split()}
    if len(norm) < 3:
        s.add("c:" + norm)
    else:
        s.update("c:" + norm[i:i + 3] for i in range(len(norm) - 2))
    return s


def _minhash(shingles: set[str], a: list[int], b: list[int]) -> tuple[int, ...]:
    hs = [int.from_bytes(hashlib.blake2b(x.encode("utf-8"), digest_size=8).digest(), "little") for x in shingles]
    return tuple(min((ai * h + bi) % _P for h in hs) for ai, bi in zip(a, b))


def cluster_subgoals(texts, threshold: float = 0.6, num_perm: int = 128, bands: int = 32) -> dict[str, str]:
    """Map each raw subgoal text to its canonical (normalized) cluster representative."""
    rows = num_perm // bands
    norms = sorted({_normalize_subgoal(t) for t in texts})
    shingle_sets = {n: _shingles(n) for n in norms}
    rng = np.random.RandomState(1234)
    a = [int(v) for v in rng.randint(1, 2 ** 31 - 1, size=num_perm)]
    b = [int(v) for v in rng.randint(0, 2 ** 31 - 1, size=num_perm)]
    sigs = {n: _minhash(shingle_sets[n], a, b) for n in norms}

    parent = {n: n for n in norms}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    candidates = set()
    for band in range(bands):
        buckets = {}
        for n in norms:
            buckets.setdefault(sigs[n][band * rows:(band + 1) * rows], []).append(n)
        for members in buckets.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    candidates.add((members[i], members[j]))

    for x, y in sorted(candidates):
        sx, sy = shingle_sets[x], shingle_sets[y]
        if (len(sx & sy) / len(sx | sy) if (sx or sy) else 1.0) >= threshold:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)

    clusters = {}
    for n in norms:
        clusters.setdefault(find(n), []).append(n)
    canonical = {n: min(members) for members in clusters.values() for n in members}
    return {t: canonical[_normalize_subgoal(t)] for t in texts}


# --------------- labels --------------- #
# (action pattern, label format over the groups without instance numbers, group holding the object instance)
_ACTION_LABELS = (
    (r"take (.+?) from .+", "take {0}", 1),
    (r"move (.+?) to (.+)", "put {0} {1}", 1),
    (r"(heat|cool|clean) (.+?) with .+", "{0} {1}", 2),
    (r"use (.+)", "use {0}", 1),
)
_WEBSHOP_NAV = frozenset({"back to search", "next >", "< prev", "description", "features", "reviews"})


def action_label(action: str):
    """take/put/heat/cool/clean/use action -> (label without instance numbers, object instance); else None."""
    a = action.lower().strip()
    for pat, fmt, obj in _ACTION_LABELS:
        m = re.fullmatch(pat, a)
        if m:
            return fmt.format(*(re.sub(r"\s+\d+$", "", g) for g in m.groups())), m.group(obj)
    return None


def webshop_action_kind(action: str):
    """search/click action -> (kind, argument) with kind in search/item/option/buy; navigation or unparsable -> None."""
    m = re.fullmatch(r"(search|click)\[(.+)\]", action.lower().strip())
    if not m:
        return None
    verb, arg = m.group(1), m.group(2).strip()
    if verb == "search":
        return "search", arg
    if arg in _WEBSHOP_NAV:
        return None
    if arg == "buy now":
        return "buy", ""
    is_asin = re.fullmatch(r"[a-z0-9]{10}", arg) is not None and any(c.isdigit() for c in arg)
    return ("item" if is_asin else "option"), arg


def _action_events(own, actions: list[str]) -> list[tuple[int, str]]:
    """ALFWorld: [(cleaned step, action label)]; the k-th distinct object instance of a label gets "#k"."""
    seen = defaultdict(list)
    out = []
    for st in sorted({st for _, st in own or [] if st is not None}):
        lab = action_label(actions[st])
        if lab is None:
            continue
        label, inst = lab
        if inst not in seen[label]:
            seen[label].append(inst)
        k = seen[label].index(inst) + 1
        out.append((st, label if k == 1 else f"{label} #{k}"))
    return out


# SciWorld actions that never make a subgoal label (navigation / observation / waiting)
_SCIWORLD_NO_LABEL = ("go ", "teleport ", "look ", "inventory", "wait", "task", "read ", "reset task")


def _sciworld_action_events(own, actions: list[str]) -> list[tuple[int, str]]:
    """SciWorld: [(cleaned step, action)]; object names carry no instance numbers, so the action is the label."""
    out = []
    for st in sorted({st for _, st in own or [] if st is not None}):
        a = " ".join(actions[st].lower().split())
        if a and not a.startswith(_SCIWORLD_NO_LABEL):
            out.append((st, a))
    return out


def _action_lsh_events(group_own: dict, group_actions: dict, threshold: float) -> dict:
    """WebShop: uid-group {traj: own} -> {traj: [(cleaned step, label)]}; search queries merged by LSH."""
    kinds = {i: [(st, webshop_action_kind(group_actions[i][st]))
                 for st in sorted({st for _, st in own or [] if st is not None})]
             for i, own in group_own.items()}
    queries = [k[1] for evs in kinds.values() for _, k in evs if k and k[0] == "search"]
    canon = cluster_subgoals(queries, threshold=threshold) if queries else {}

    def label(kind, arg):
        return {"search": f"search: {canon.get(arg, arg)}", "buy": "buy"}.get(kind, f"{kind}: {arg}")

    return {i: [(st, label(*k)) for st, k in evs if k] for i, evs in kinds.items()}


# --------------- beliefs on rollouts --------------- #
def _clean_actions(states: list[list[dict]], actions: list[list[str]], envs):
    """One uid-group -> per trajectory: actions kept by envs.clean_trajectory and their original step indices."""
    state_to_idx, idx_to_state = {}, {}
    for traj in states:
        for step in traj:
            key = to_hashable(step["state"])
            if key not in state_to_idx:
                state_to_idx[key] = len(state_to_idx)
                idx_to_state[state_to_idx[key]] = step["state"]
    trajectory = [[(state_to_idx[to_hashable(s[j]["state"])], a[j], state_to_idx[to_hashable(s[j + 1]["state"])],
                    s[j]["reward"], s[j + 1]["reward"]) for j in range(len(s) - 1)]
                  for s, a in zip(states, actions)]
    kept_actions, orig_indices = [], []
    for raw_actions, ctraj in zip(actions, envs.clean_trajectory(trajectory, idx_to_state)):
        f_actions, f_orig, ptr = [], [], 0
        for (_, action, _, _, _) in ctraj:
            while ptr < len(raw_actions) and raw_actions[ptr] != action:
                ptr += 1
            if ptr < len(raw_actions):
                f_actions.append(action)
                f_orig.append(ptr)
                ptr += 1
        kept_actions.append(f_actions)
        orig_indices.append(f_orig)
    return kept_actions, orig_indices


def _uid_groups(uid_list: list) -> list[tuple[int, int]]:
    """Contiguous [start, end) ranges of equal uid."""
    groups, start = [], 0
    for idx in range(1, len(uid_list)):
        if uid_list[idx] != uid_list[start]:
            groups.append((start, idx))
            start = idx
    return groups + [(start, len(uid_list))] if uid_list else []


def annotate_spar_beliefs(total_batch_list, config, tokenizer, envs, actor_rollout_wg):
    """Store belief_state / next_belief_state (beliefs at the state before / after each step) on every step.

    envs.state_preprocess runs on copies so anchor_obs stays the env's own string.
    """
    _LLM_TIMING.update(time_s=0.0, calls=0, prompts=0)
    work = [[dict(step) for step in traj] for traj in total_batch_list]
    raw_states, raw_actions = envs.state_preprocess(work, tokenizer)
    trajs = []
    for start, end in _uid_groups([traj[0]["uid"] for traj in work]):
        try:
            task = envs.tasks[start % len(envs.tasks)]
        except (AttributeError, IndexError, TypeError):
            task = "complete the task"
        kept, orig_idx = _clean_actions(raw_states[start:end], raw_actions[start:end], envs)
        for i in range(start, end):
            trajs.append({"group": start, "task": task, "won": sum(s["reward"] for s in raw_states[i]) > 0,
                          "actions": kept[i - start], "orig_idx": orig_idx[i - start],
                          "n_states": len(total_batch_list[i])})

    beliefs = _order_recent_beliefs(trajs, tokenizer, actor_rollout_wg, config)
    for traj, row in zip(total_batch_list, beliefs):
        for j, step in enumerate(traj):
            step["belief_state"] = row[j] if j < len(row) else frozenset()
            step["next_belief_state"] = row[j + 1] if j + 1 < len(row) else (row[-1] if row else frozenset())

    n_active = sum(1 for traj in total_batch_list for step in traj if step["active_masks"])
    n_belief = sum(1 for traj in total_batch_list for step in traj if step["active_masks"] and step.get("belief_state"))
    print(f"[SPAR] graphgpo backend (order_recent): {n_belief}/{n_active} active steps carry a subgoal belief")
    print(f"[SPAR TIMING] subgoal-pipeline LLM total: {_LLM_TIMING['time_s']:.2f}s over "
          f"{_LLM_TIMING['calls']} generate_sequences calls ({_LLM_TIMING['prompts']} prompts)")
    return total_batch_list


def _order_recent_beliefs(trajs: list[dict], tokenizer, actor_rollout_wg, config) -> list[list[frozenset]]:
    """trajs[i]: {"group", "task", "won", "actions" (cleaned), "orig_idx" (cleaned idx -> original step), "n_states"}
    -> per trajectory, per original state position: frozenset() or frozenset({label})"""
    beliefs = [[frozenset()] * t["n_states"] for t in trajs]
    if not trajs:
        return beliefs
    env_name = config.env.env_name.lower()
    env = "webshop" if "webshop" in env_name else "sciworld" if "sciworld" in env_name else "alfworld"
    prompts = [subgoal_prompt(t["task"], t["actions"], t["won"], env) for t in trajs]
    responses = run_llm_batch(prompts, tokenizer, actor_rollout_wg, config,
                              max_tokens=int(config.algorithm.get("spar_belief_max_tokens", 2048)),
                              json_schema=SUBGOAL_SCHEMA)
    own = [_parse_subgoals(r, len(t["actions"])) for r, t in zip(responses, trajs)]
    _dump_subgoal_records([{"mode": "order_recent", "group": t["group"], "won": t["won"],
                            "n_actions": len(t["actions"]), "resp_tokens": len(tokenizer.encode(r)),
                            "parsed": o is not None, "response": r}
                           for t, r, o in zip(trajs, responses, own)])

    by_group = defaultdict(list)
    for i, t in enumerate(trajs):
        by_group[t["group"]].append(i)
    thr = float(config.algorithm.spar.get("lsh_threshold", 0.6))
    label_mode = config.algorithm.spar.get("subgoal_label", "text")
    stats = Counter(parse_fail=sum(o is None for o in own))
    for idx in by_group.values():
        texts = [s for i in idx if own[i] for s, _ in own[i]]
        if not texts:
            continue
        if label_mode == "action":
            events = _sciworld_action_events if env == "sciworld" else _action_events
            labeled = {i: events(own[i], trajs[i]["actions"]) for i in idx}
        elif label_mode == "action_lsh":
            labeled = _action_lsh_events({i: own[i] for i in idx}, {i: trajs[i]["actions"] for i in idx}, thr)
        else:
            canon = cluster_subgoals(texts, threshold=thr)
            labeled = {i: [(st, canon[s]) for s, st in own[i] or [] if st is not None] for i in idx}
        stats["labels"] += len({lab for evs in labeled.values() for _, lab in evs})
        for i in idx:
            events = sorted((trajs[i]["orig_idx"][st], lab) for st, lab in labeled[i])
            cur, e, row = frozenset(), 0, []
            for j in range(trajs[i]["n_states"]):
                while e < len(events) and events[e][0] < j:
                    cur = frozenset({events[e][1]})
                    e += 1
                row.append(cur)
            beliefs[i] = row
            stats["trajs_with_subgoal"] += bool(events)
    stats["trajs"] = len(trajs)
    print(f"[SPAR v2 recent] label={label_mode} {dict(stats)}")
    return beliefs


# ---------------------------------------------------------- #
# ------------- Step returns on the subgoal graph ------------ #
# ---------------------------------------------------------- #
def _belief_node_keys(obs: np.ndarray, beliefs: np.ndarray) -> np.ndarray:
    # node = (state, belief) encoded as one string: GraphGPO's Dijkstra compares node keys,
    # so they must share a type. Empty belief and the shared 'success' terminal keep the plain key.
    keys = np.empty(len(obs), dtype=object)
    for i, (o, b) in enumerate(zip(obs, beliefs)):
        keys[i] = o if (not b or o == "success") else f"{o} || SG:{','.join(str(x) for x in sorted(b))}"
    return keys


def compute_graphgpo_step_returns(batch: DataProto, gamma: float, normalize_distance: bool = False,
                                  enable_similarity: bool = False, similarity_thresh: float = 0.95) -> torch.Tensor:
    """GraphGPO graph + shortest-path returns (Eq. 5) with subgoal-split graph nodes.

    Graph nodes use graph_obs/next_graph_obs (raw obs + location/holding + moving history);
    step groups in the advantage keep using anchor_obs.
    """
    from recipe.GraphGPO import core_graph

    nt = batch.non_tensor_batch
    view = DataProto(
        batch=batch.batch,
        non_tensor_batch={
            **nt,
            "anchor_obs": _belief_node_keys(nt["graph_obs"], nt["belief_state"]),
            "next_obs": _belief_node_keys(nt["next_graph_obs"], nt["next_belief_state"]),
        },
        meta_info=batch.meta_info,
    )
    Gs = core_graph.ComplexGraph.from_data(view, enable_similarity=enable_similarity,
                                           similarity_thresh=similarity_thresh)
    core_graph.ComplexGraph.Calculate_all_shortest_path(Gs)
    return core_graph.compute_graph_path_returns(batch=view, Gs=Gs, gamma=gamma,
                                                 normalize_distance=normalize_distance)


# ---------------------------------------------------------- #
# ------------------------ Advantage ----------------------- #
# ---------------------------------------------------------- #
def compute_spar_outcome_advantage(token_level_rewards: torch.Tensor,
                                   step_rewards: torch.Tensor,
                                   response_mask: torch.Tensor,
                                   anchor_obs: np.ndarray,
                                   index: np.ndarray,
                                   traj_index: np.ndarray,
                                   epsilon: float = 1e-6,
                                   step_advantage_w: float = 1.0,
                                   episode_advantage_w: float = 1.0,
                                   mode: str = "mean_std_norm"):
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    step_group_uids = build_step_group(anchor_obs, index)
    step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std)

    if episode_advantage_w != 0.0:
        episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon,
                                                 remove_std)
        scores = step_advantage_w * step_advantages + episode_advantage_w * episode_advantages
    else:
        scores = step_advantage_w * step_advantages
    return scores, scores


def episode_norm_reward(token_level_rewards: torch.Tensor,
                        response_mask: torch.Tensor,
                        index: np.array,
                        traj_index: np.array,
                        epsilon: float = 1e-6,
                        remove_std: bool = True,
                        compute_mean_std_cross_steps: bool = True,
                        ):
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages


def build_step_group(anchor_obs: np.array, index: np.array):
    step_group_uids = np.empty(len(anchor_obs), dtype=object)
    group_size: List[int] = []
    for idx in np.unique(index):
        indices = np.where(index == idx)[0]
        clusters = defaultdict(list)
        for i, obs in enumerate(anchor_obs[indices]):
            clusters[to_hashable(obs)].append(indices[i])
        for original_indices in clusters.values():
            uid = str(uuid.uuid4())
            group_size.append(len(original_indices))
            for original_idx in original_indices:
                step_group_uids[original_idx] = uid

    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}")

    print(f"Avg size of step-level group: {np.mean(group_size)}")
    return step_group_uids


def step_norm_reward(step_rewards: torch.Tensor,
                     response_mask: torch.Tensor,
                     index: np.array,
                     epsilon: float = 1e-6,
                     remove_std: bool = True,
                     ):
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return step_advantages
