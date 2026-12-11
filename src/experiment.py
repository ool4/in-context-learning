from collections import OrderedDict
import re
import os
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import torch
from tqdm.notebook import tqdm

from eval import get_model_from_run

from samplers import get_data_sampler
from tasks import get_task_sampler
from models import LeastSquaresModel, RidgeRegressionModel, NNModel, GDModel
from pathlib import Path
from base_models import NeuralNetwork

run_dir = "/scratch/ool2004/SoDL/in-context-learning/models"

save_dir="/scratch/ool2004/SoDL/in-context-learning/figures"

lin = "linear_regression/pretrained"

noisy_half = "noisy_linear_regression_0.5/a45e0858-e973-4e57-aa95-9eceda0493ff"

noisy_1 = "noisy_linear_regression_1/647fc062-0bda-4581-b3c1-daee4f834836"

MODELS = [lin, noisy_half, noisy_1]



batch_size = 1200

steps = 5

NOISE_LEVELS = [0.1, 0.3, 0.5, 0.8, 1.0]

def get_ols_weights(xs,ys, n_context):
    train_xs, train_ys = xs[:, :n_context - 1], ys[:, :n_context - 1]
    w_ols, _, _, _ = torch.linalg.lstsq(
                train_xs, train_ys.unsqueeze(2), driver=None)


    return w_ols

def get_ridge_weights(xs, ys, ridge_lambda, n_context):
    train_xs, train_ys = xs[:, : n_context - 1], ys[:, : n_context - 1]

    xtx = train_xs.transpose(1, 2) @ train_xs

    identity = torch.eye(
                xs.shape[2],
                device=xs.device,
                dtype=xs.dtype
            ).unsqueeze(0)

    regularized_xtx = xtx + ridge_lambda * identity

    # X^T y
    xty = train_xs.transpose(1, 2) @ train_ys.unsqueeze(-1)

    # Ridge solution
    w_ridge = torch.linalg.solve(regularized_xtx, xty)
    return w_ridge

def plot_with_ci(x, losses, label):

    mean = losses.mean(axis=0)

    # Standard error
    sem = losses.std(axis=0, ddof=1) / np.sqrt(losses.shape[0])

    # 95% confidence interval
    ci = 1.96 * sem

    # Plot mean curve
    plt.plot(x, mean, lw=2, label=label)

    # Plot confidence band
    plt.fill_between(
        x,
        mean - ci,
        mean + ci,
        alpha=0.15
    )


def recover_transformer_weights(model, xs, ys):
    batch_size, _, n_dims = xs.shape

    basis = torch.eye(n_dims)
    basis = basis.unsqueeze(0).expand(batch_size, -1, -1)

    # Append basis vectors to the context.
    xs_extended = torch.cat([xs, basis], dim=1)

    # Placeholder labels for query points.
    ys_extended = torch.cat([
        ys,
        torch.zeros(batch_size, n_dims)
    ], dim=1)

    # Only retrieve predictions at the basis-vector positions.
    inds = list(range(xs.shape[1], xs.shape[1] + n_dims))

    preds = model(xs_extended, ys_extended, inds=inds)
    return preds.unsqueeze(-1)

#Need to check this is good, makes sure the
#add GD model
def run_linear_experiment(
    model, noise_std, n_dims, n_context=65, seeds=None,
    save_dir="./figures" ):
    results = {}

    sample_lst = ["gaussian", "uniform", "laplace"]
    
    for i in sample_lst:
        sampler = get_data_sampler(
        i,
        n_dims=n_dims)

        task_sampler = get_task_sampler(
        "noisy_linear_regression",
        n_dims,
        batch_size, noise_std = noise_std)
        
        linear = LeastSquaresModel()
        
        three_nn = NNModel(n_neighbors=3)
        #four_nn =  NNModel(n_neighbors=4)
        #five_nn =  NNModel(n_neighbors=5)
    

        ridge = RidgeRegressionModel(sigma=noise_std)
        gd_model = GDModel(NeuralNetwork, 
                           {'in_size': n_dims, 'hidden_size':100, 'out_size' :1},
                             opt_alg = 'adam', batch_size = 64, lr = 1e-2, num_steps = steps)
        task = task_sampler()
        xs = sampler.sample_xs(b_size=batch_size, n_points=n_context)
        ys = task.evaluate(xs)

        gd_preds = gd_model.__call__(xs, ys)

        with torch.no_grad():
            model_preds = model(xs, ys)
            lin_preds = linear.__call__(xs, ys)
            nn_preds = three_nn.__call__(xs, ys)
            ridge_preds = ridge.__call__(xs, ys)
            #print("Getting Transformer weights")
            w_transformer = recover_transformer_weights(model, xs, ys)
            

        #print("Getting weights")
        
        w_ols = get_ols_weights(xs, ys, n_context)

        w_ridge = get_ridge_weights(xs, ys, ridge_lambda=noise_std**2, n_context=n_context)

        
        

        ols_error = ((w_transformer - w_ols) ** 2).sum(dim=(-2, -1)) / n_dims

        ridge_error = ((w_transformer - w_ridge) ** 2).sum(dim=(-2, -1)) / n_dims
        
        metric = task.get_metric()
        model_loss = metric(model_preds, ys).numpy()
        lin_loss = metric(lin_preds, ys).numpy()

        three_loss = metric(nn_preds, ys).numpy()
        #four_loss = metric(four, ys).numpy()
        #five_loss = metric(five, ys).numpy()

        ridge_loss = metric(ridge_preds, ys).numpy()

        gd_loss = metric(gd_preds.cpu(), ys.cpu()).numpy()

        model_excess = model_loss - ridge_loss
        lin_excess = lin_loss - ridge_loss
        three_excess = three_loss - ridge_loss
        gd_excess = gd_loss - ridge_loss


             
        results[i] = {
            "OLS": np.abs(ols_error),
            "Ridge": np.abs(ridge_error)
        }
        

        x = np.arange(1, n_context + 1)
        plot_with_ci(x, model_loss, "Transformer")
        plot_with_ci(x, lin_loss, "OLS")
        plot_with_ci(x, three_loss, "NN, k=3")
        plot_with_ci(x, ridge_loss, "Ridge")
        plot_with_ci(x, gd_loss, f"Gradient Descent, k={steps}")
  
        plt.xlabel("# in-context examples")
        bot, top = plt.ylim()
        if top > 50:
            plt.ylim(0,50)
        plt.ylabel("squared error")
        plt.legend()
        plt.tight_layout()

        # Save figure
        save_path = os.path.join(
            save_dir,
            f"linear_regression_noise_{noise_std}_{i}.png"
        )

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        #plots for excess error

        
        plt.plot(model_excess.mean(axis=0), lw=2, label="Transformer")
        plt.plot(lin_excess.mean(axis=0), lw=2, label="OLS")
        plt.plot(three_excess.mean(axis=0), lw=2, label="NN, k=3")
        plt.plot(gd_excess.mean(axis=0), lw =2, label= f"Gradient Descent, k={steps}")
        bot, top = plt.ylim()
        if top > 50:
            plt.ylim(0,50)
        plt.xlabel("# in-context examples")
        plt.ylabel("Excess Error over Bayes-optimal ridge")
        plt.legend()
        plt.tight_layout()

        # Save figure
        save_path = os.path.join(
            save_dir,
            f"linear_regression_noise_excess_{noise_std}_{i}.png"
        )

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved figures to: {save_path}")
        del gd_model

    return results


for path in MODELS:
    run_path = os.path.join(run_dir, path)
    base = os.path.dirname(path)

    model, conf = get_model_from_run(run_path)
    n_dims = conf.model.n_dims
    errors = {}
    dir = os.path.join(save_dir, base)
    Path(dir).mkdir(exist_ok=True)
    for std in NOISE_LEVELS:
        res = run_linear_experiment(model=model, noise_std=std, n_dims=n_dims, save_dir=dir)
        for dist, error in res.items():
            errors.setdefault(dist, {})
            errors[dist][std] = error

    winners = {
    dist: {
        std: min(
            algo_errors,
            key=lambda algo: algo_errors[algo].mean().item()
        )
        for std, algo_errors in noise_results.items()
    }
    for dist, noise_results in errors.items()
    }

    df = pd.DataFrame(winners)

    numeric_df = df.replace({"OLS": 0, "Ridge": 1})

    plt.figure(figsize=(8, 5))

    sns.heatmap(
        numeric_df,
        annot=df,
        fmt="",
        cmap=["cornflowerblue", "salmon"],
        cbar=False,
        linewidths=0.5
    )

    plt.xlabel("Noise standard deviation")
    plt.ylabel("Distribution")
    plt.title("Best Performing Algorithm")
    plt.tight_layout()
    save_path = os.path.join(
            dir,
            f"Heat_map_{base}.png"
        )
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Heat map to: {save_path}")


    



