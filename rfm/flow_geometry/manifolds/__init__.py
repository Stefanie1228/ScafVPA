"""Copyright (c) Meta Platforms, Inc. and affiliates."""

from rfm.flow_geometry.manifolds.analog_bits import MultiAtomAnalogBits
from rfm.flow_geometry.manifolds.euclidean import EuclideanWithLogProb
from rfm.flow_geometry.manifolds.flat_torus import FlatTorus01FixFirstAtomToOrigin, FlatTorus01FixFirstAtomToOriginWrappedNormal
from rfm.flow_geometry.manifolds.null import NullManifoldWithDeltaRandom
from rfm.flow_geometry.manifolds.product import ProductManifoldWithLogProb
from rfm.flow_geometry.manifolds.simplex import FlatDirichletSimplex, MultiAtomFlatDirichletSimplex
