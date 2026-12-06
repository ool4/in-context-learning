import math

import torch


class DataSampler:
    def __init__(self, n_dims):
        self.n_dims = n_dims

    def sample_xs(self):
        raise NotImplementedError


def get_data_sampler(data_name, n_dims, **kwargs):
    names_to_classes = {
        "gaussian": GaussianSampler,
        "uniform" : UniformSampler,
        "laplace" : LaplaceSampler
    }
    if data_name in names_to_classes:
        sampler_cls = names_to_classes[data_name]
        return sampler_cls(n_dims, **kwargs)
    else:
        print("Unknown sampler")
        raise NotImplementedError


def sample_transformation(eigenvalues, normalize=False):
    n_dims = len(eigenvalues)
    U, _, _ = torch.linalg.svd(torch.randn(n_dims, n_dims))
    t = U @ torch.diag(eigenvalues) @ torch.transpose(U, 0, 1)
    if normalize:
        norm_subspace = torch.sum(eigenvalues**2)
        t *= math.sqrt(n_dims / norm_subspace)
    return t


class GaussianSampler(DataSampler):
    def __init__(self, n_dims, bias=None, scale=None):
        super().__init__(n_dims)
        self.bias = bias
        self.scale = scale

    def sample_xs(self, n_points, b_size, n_dims_truncated=None, seeds=None):
        if seeds is None:
            xs_b = torch.randn(b_size, n_points, self.n_dims)
        else:
            xs_b = torch.zeros(b_size, n_points, self.n_dims)
            generator = torch.Generator()
            assert len(seeds) == b_size
            for i, seed in enumerate(seeds):
                generator.manual_seed(seed)
                xs_b[i] = torch.randn(n_points, self.n_dims, generator=generator)
        if self.scale is not None:
            xs_b = xs_b @ self.scale
        if self.bias is not None:
            xs_b += self.bias
        if n_dims_truncated is not None:
            xs_b[:, :, n_dims_truncated:] = 0
        return xs_b

class UniformSampler(DataSampler):
    def __init__(self, n_dims, low=-math.sqrt(3), high=math.sqrt(3)):
        super().__init__(n_dims)
        assert high > low
        self.low = low
        self.high = high

    def sample_xs(self, n_points, b_size, n_dims_truncated=None, seeds=None):

        xs_b = torch.empty(b_size, n_points, self.n_dims)

        if seeds is None:
            xs_b.uniform_(self.low, self.high)
        else:
            assert len(seeds) == b_size

            for i, seed in enumerate(seeds):
                generator = torch.Generator()
                generator.manual_seed(seed)
                xs_b[i] = torch.rand(
                    n_points, self.n_dims, generator=generator
                ) * (self.high - self.low) + self.low

        if n_dims_truncated is not None:
            xs_b[:, :, n_dims_truncated:] = 0

        return xs_b

class LaplaceSampler(DataSampler):
    def __init__(self, n_dims, loc=0.0, scale=1.0 / math.sqrt(2)):
        super().__init__(n_dims)
        self.loc = loc
        self.scale = scale

    def sample_xs(self, n_points, b_size, n_dims_truncated=None, seeds=None):
        xs_b = torch.empty(b_size, n_points, self.n_dims)

        if seeds is None:
            xs_b = torch.distributions.Laplace(
                self.loc, self.scale
            ).sample((b_size, n_points, self.n_dims))
        else:
            assert len(seeds) == b_size

            for i, seed in enumerate(seeds):
                generator = torch.Generator()
                generator.manual_seed(seed)

                # Inverse CDF sampling allows reproducible per-batch seeds.
                u = torch.rand(
                    n_points, self.n_dims, generator=generator
                ) - 0.5

                xs_b[i] = self.loc - self.scale * torch.sign(u) * torch.log1p(
                    -2 * torch.abs(u)
                )

        if n_dims_truncated is not None:
            xs_b[:, :, n_dims_truncated:] = 0

        return xs_b
