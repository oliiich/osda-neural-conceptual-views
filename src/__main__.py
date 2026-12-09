from .pipeline import run

if __name__ == "__main__":
    result = run()
    print(result["model_metrics"].to_string(index=False))
    print(result["fidelity"].to_string(index=False))
