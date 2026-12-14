from control_lab import PID, lqr, mpc


def main() -> None:
    pid = PID(kp=2, ki=0.1, kd=0.05, limit=1)
    x = 0.0
    for step in range(90):
        v = pid.step(1 - x, 1 / 30)
        x += v / 30
    pid.reset()
    print(lqr(1 - x, 1 / 30, 1), mpc(x, [1.0] * 30, 1 / 30, 1))


if __name__ == "__main__":
    main()
