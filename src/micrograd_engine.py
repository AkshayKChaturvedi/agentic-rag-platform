import math
import random


class Value:
    """Stores a single scalar value and its gradient for reverse-mode autodiff."""

    def __init__(self, data: float, _children=(), _op: str = "", label: str = ""):
        self.data = float(data)
        self.grad = 0.0
        # Internal variables used for autograd graph construction
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # TODO (Step 1): Apply chain rule for addition (local derivative = 1.0)
            # Remember: use += so gradients accumulate if a variable is used multiple times!
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # TODO (Step 2): Apply product rule: d(x*y)/dx = y, d(x*y)/dy = x
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            # TODO (Step 3): Power rule: d(x^n)/dx = n * x^(n-1)
            self.grad += other*(self.data**(other-1))*out.grad

        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), "tanh")

        def _backward():
            # TODO (Step 4): Derivative of tanh(x) is (1 - tanh(x)^2)
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(0.0 if self.data < 0 else self.data, (self,), "ReLU")

        def _backward():
            # TODO (Step 5): Derivative is 1 if out.data > 0 else 0
            if out.data > 0:
             self.grad = Value(1.0)
            else:
             self.grad = Value(0.0)
        
        out._backward = _backward
        return out

    def backward(self):
        """Runs reverse-mode autodiff from this node back through the computational graph."""
        # TODO (Step 6): Build a topological ordering of all children in the graph
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Seed the output gradient dL/dL = 1.0 and propagate backwards
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    # --- Helper Operator Overloads (Already Completed for Convenience) ---
    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1


class Neuron:
    """A single artificial neuron with weights w and bias b."""

    def __init__(self, nin: int):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # w * x + b passed through tanh activation
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    """A layer of neurons."""

    def __init__(self, nin: int, nout: int):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    """Multi-Layer Perceptron built from scalar Value neurons."""

    def __init__(self, nin: int, nouts: list[int]):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


if __name__ == "__main__":
    # Quick sanity check once you fill in Steps 3-5
    x1 = Value(2.0, label="x1")
    x2 = Value(0.0, label="x2")
    w1 = Value(-3.0, label="w1")
    w2 = Value(1.0, label="w2")
    b = Value(6.8813735870195432, label="b")

    n = x1 * w1 + x2 * w2 + b
    o = n.tanh()
    o.backward()

    print(f"Output o: {o}")
    print(f"x1.grad (expected -1.5000): {x1.grad:.4f}")
    print(f"w1.grad (expected  1.0000): {w1.grad:.4f}")
    print(f"x2.grad (expected  0.5000): {x2.grad:.4f}")
    print(f"w2.grad (expected  0.0000): {w2.grad:.4f}")

    # Train a 2-layer MLP (3 inputs -> 4 hidden -> 4 hidden -> 1 output)
    model = MLP(3, [4, 4, 1])
    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    ys = [1.0, -1.0, -1.0, 1.0]

    for step in range(20):
        # 1. Forward pass
        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

        # 2. Zero gradients before backward pass!
        for p in model.parameters():
            p.grad = 0.0

        # 3. Backward pass
        loss.backward()

        # 4. Gradient descent update
        for p in model.parameters():
            p.data += -0.05 * p.grad

        if step % 5 == 0 or step == 19:
            print(f"Step {step:2d} | Loss: {loss.data:.4f}")

