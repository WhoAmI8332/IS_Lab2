import math
import random
import matplotlib.pyplot as plt

def sigmoid(x):
	if x >= 0:
		e = math.exp(-x)
		return 1.0 / (1.0 + e)
	else:
		e = math.exp(x)
		return e / (1.0 + e)


def sigmoid_derivative_from_output(a):
	return a * (1.0 - a)


class SimpleMLP:
	def __init__(self, hidden_neurons=6, seed=42):
		random.seed(seed)
		self.h = hidden_neurons
		self.w_in_h = [random.uniform(-0.5, 0.5) for _ in range(self.h)]
		self.b_h = [0.0 for _ in range(self.h)]
		self.w_h_out = [random.uniform(-0.5, 0.5) for _ in range(self.h)]
		self.b_out = 0.0

	def forward(self, x):
		z_h = []
		a_h = []
		for i in range(self.h):
			z = x * self.w_in_h[i] + self.b_h[i]
			z_h.append(z)
			a_h.append(sigmoid(z))
		y_hat = self.b_out
		for i in range(self.h):
			y_hat += a_h[i] * self.w_h_out[i]
		return a_h, y_hat, z_h

	def predict(self, xs):
		preds = []
		for x in xs:
			_, y_hat, _ = self.forward(x)
			preds.append(y_hat)
		return preds

	def train(self, xs, ys, lr=0.05, epochs=5000):
		mse_history = []
		for epoch in range(epochs):
			se_sum = 0.0
			for x, y in zip(xs, ys):
				a_h, y_hat, z_h = self.forward(x)
				error = y_hat - y
				se_sum += error * error

				dL_dyhat = 2.0 * error
				for i in range(self.h):
					self.w_h_out[i] -= lr * (dL_dyhat * a_h[i])
				self.b_out -= lr * dL_dyhat

				for i in range(self.h):
					da_dz = sigmoid_derivative_from_output(a_h[i])
					dL_dz = dL_dyhat * self.w_h_out[i] * da_dz
					self.w_in_h[i] -= lr * (x * dL_dz)
					self.b_h[i] -= lr * dL_dz

			mse_history.append(se_sum / float(len(xs)))
		return mse_history


def target_function(x):
	return (
		(1.0 + 0.6 * math.sin(2.0 * math.pi * x / 0.7)) + 0.3 * math.sin(2.0 * math.pi * x)
	) / 2.0


def main():
	xs = []
	start = 0.1
	step = 1.0 / 22.0
	while len(xs) < 20:
		x = start + len(xs) * step
		if x >= 1.0:
			break
		xs.append(x)
	ys = [target_function(x) for x in xs]
	net = SimpleMLP(hidden_neurons=6, seed=42)
	print("Training...")
	net.train(xs, ys, lr=0.05, epochs=100000)
	preds = net.predict(xs)
	mse = sum((p - y) ** 2 for p, y in zip(preds, ys)) / float(len(ys))
	print("Final MSE:", round(mse, 6))
	print("Some predictions:")
	for i in range(min(5, len(xs))):
		print(round(xs[i], 4), round(ys[i], 4), round(preds[i], 4))
	print("\nLearned weights (input->hidden):", [round(w, 6) for w in net.w_in_h])
	print("Learned biases (hidden):", [round(b, 6) for b in net.b_h])
	print("Learned weights (hidden->output):", [round(w, 6) for w in net.w_h_out])
	print("Learned bias (output):", round(net.b_out, 6))

	plt.plot(xs, ys, label='Target Function')
	plt.plot(xs, preds, label='Predictions')
	plt.legend()
	plt.show()


if __name__ == "__main__":
	main()
