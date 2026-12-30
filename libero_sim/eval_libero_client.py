"""Closed-loop LIBERO-Spatial evaluation client (runs with MUJOCO_GL=egl)."""

import argparse
import base64
import collections
import json
import math
import os
import urllib.request

import imageio
import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _extract_state(obs: dict) -> np.ndarray:
    return np.concatenate(
        [
            obs["robot0_eef_pos"],
            _quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server_url", default="http://127.0.0.1:8765")
    parser.add_argument("--task_suite", default="libero_spatial")
    parser.add_argument("--bddl_root", default="/root/autodl-tmp/jepa_dots2/libero_sim/LIBERO/libero/libero/bddl_files")
    parser.add_argument("--num_trials_per_task", type=int, default=50)
    parser.add_argument("--replan_steps", type=int, default=4)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=220)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--task_ids", type=str, default="")
    parser.add_argument("--send_prev_obs", action="store_true", default=False,
                        help="Send exact t-1 obs/state to server (matches 20Hz training t_prev=t-1)")
    args = parser.parse_args()

    os.makedirs(args.video_dir, exist_ok=True)
    suite = benchmark.get_benchmark_dict()[args.task_suite]()

    task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()] if args.task_ids else list(range(suite.n_tasks))
    total_eps, total_succ = 0, 0
    per_task_results = []

    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        bddl_path = os.path.join(args.bddl_root, task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=args.resolution,
            camera_widths=args.resolution,
        )
        env.seed(args.seed)

        task_succ = 0
        for ep_idx in range(args.num_trials_per_task):
            env.reset()
            obs = env.set_init_state(init_states[ep_idx % len(init_states)])
            _post_json(f"{args.server_url}/reset", {})

            action_plan = collections.deque()
            replay_frames = []
            prev_ag, prev_wr, prev_state = None, None, None
            done = False
            t = 0

            while t < args.max_steps + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                ag_raw = np.ascontiguousarray(obs["agentview_image"])
                wr_raw = np.ascontiguousarray(obs["robot0_eye_in_hand_image"])
                state_8 = _extract_state(obs)
                if ep_idx == 0:
                    replay_frames.append(np.ascontiguousarray(ag_raw[::-1, ::-1]))

                if not action_plan:
                    payload = {
                        "h": ag_raw.shape[0],
                        "w": ag_raw.shape[1],
                        "agentview_b64": base64.b64encode(ag_raw.tobytes()).decode("ascii"),
                        "wrist_b64": base64.b64encode(wr_raw.tobytes()).decode("ascii"),
                        "state": state_8.tolist(),
                        "instruction": str(task.language),
                    }
                    if args.send_prev_obs and prev_ag is not None:
                        payload["prev_agentview_b64"] = base64.b64encode(prev_ag.tobytes()).decode("ascii")
                        payload["prev_wrist_b64"] = base64.b64encode(prev_wr.tobytes()).decode("ascii")
                        payload["prev_state"] = prev_state.tolist()
                    resp = _post_json(f"{args.server_url}/infer", payload)
                    chunk = resp["actions"]
                    action_plan.extend(chunk[: args.replan_steps])

                prev_ag, prev_wr, prev_state = ag_raw, wr_raw, state_8
                action = action_plan.popleft()
                obs, reward, done, info = env.step(action)
                if done:
                    task_succ += 1
                    total_succ += 1
                    break
                t += 1

            total_eps += 1
            if ep_idx == 0 and replay_frames:
                tag = "succ" if done else "fail"
                vp = os.path.join(args.video_dir, f"task{task_id:02d}_ep00_{tag}.mp4")
                imageio.mimwrite(vp, replay_frames, fps=20)

        env.close()
        rate = task_succ / args.num_trials_per_task * 100.0
        per_task_results.append({
            "task_id": task_id,
            "language": task.language,
            "success": task_succ,
            "trials": args.num_trials_per_task,
            "rate_pct": round(rate, 1),
        })
        print(f"[Task {task_id:02d}/{suite.n_tasks}] {task_succ}/{args.num_trials_per_task} ({rate:.1f}%) | {task.language}", flush=True)

    overall = total_succ / max(1, total_eps) * 100.0
    print("=" * 70, flush=True)
    print(f"OVERALL LIBERO-SPATIAL SUCCESS: {total_succ}/{total_eps} ({overall:.2f}%)", flush=True)
    summary_name = f"eval_summary_{args.task_ids.replace(',', '_')}.json" if args.task_ids else "eval_summary.json"
    summary_p = os.path.join(args.video_dir, summary_name)
    with open(summary_p, "w") as f:
        json.dump({"overall_pct": round(overall, 2), "total_succ": total_succ, "total_eps": total_eps, "tasks": per_task_results}, f, indent=2)


if __name__ == "__main__":
    main()
