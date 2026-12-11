import tyro

def main():
    from tools.eval.run_libero_eval_real_robot import eval_libero_real_robot

    tyro.cli(eval_libero_real_robot)

if __name__ == "__main__":
    main()
