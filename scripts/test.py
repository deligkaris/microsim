import subprocess


def main():
    # the simulation tests, then the tests of the code that builds its input files
    codes = []
    for folder in ["./microsim/test", "./microsim_inputs/test"]:
        args = [
            "python",
            "-m",
            "unittest",
            "discover",
            "--start-directory",
            folder,
            "--pattern",
            "test_*.py",
        ]
        codes.append(subprocess.run(args).returncode)
    exit(max(codes))
