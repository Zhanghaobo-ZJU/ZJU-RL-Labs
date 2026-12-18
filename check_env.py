"""一键检查强化学习实验课运行环境。"""
import sys


def main():
    print(f"Python version: {sys.version.split()[0]}")
    required = ["numpy", "matplotlib", "gymnasium", "torch"]
    failed = []
    for pkg in required:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "unknown")
            print(f"[OK] {pkg:12s} {ver}")
        except ImportError as e:
            print(f"[FAIL] {pkg:12s} -> {e}")
            failed.append(pkg)

    if failed:
        print("\n存在缺失依赖，请运行: pip install -r requirements.txt")
        sys.exit(1)

    import gymnasium as gym
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[OK] PyTorch device: {device}")

    for env_id in ["FrozenLake-v1", "CliffWalking-v0", "CartPole-v1", "Pendulum-v1"]:
        env = gym.make(env_id)
        obs, _ = env.reset(seed=0)
        action = env.action_space.sample()
        env.step(action)
        env.close()
        print(f"[OK] Gymnasium env: {env_id}")

    print("\nALL CHECKS PASSED! 你可以顺利完成全部 7 次强化学习实验。")


if __name__ == "__main__":
    main()
