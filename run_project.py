from src.pipeline import run

if __name__ == "__main__":
    result = run()
    print("\nModel performance on held-out test set:")
    print(result["model_metrics"].to_string(index=False))
    print("\nSurrogate agreement with each black box:")
    print(result["fidelity"].to_string(index=False))
    print("\nClass separation:")
    print(result["class_separation"].to_string(index=False))
