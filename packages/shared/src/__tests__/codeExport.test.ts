import { describe, expect, it } from "vitest";
import {
  generatePseudocode,
  generateNumPy,
  generateTFJS,
  DEFAULT_NETWORK,
  DEFAULT_TRAINING,
  DEFAULT_FEATURES,
} from "../index.js";
import type {
  NetworkSnapshot,
  NetworkConfig,
  FeatureFlags,
} from "@nn-playground/engine";
import { l2Penalty, l2PenaltyGradient } from "@nn-playground/engine";

const mockConfig: NetworkConfig = {
  ...DEFAULT_NETWORK,
  inputSize: 2,
  hiddenLayers: [2], // 2 -> 2 -> 1
};

const multiclassConfig: NetworkConfig = {
  ...mockConfig,
  outputSize: 3,
  outputActivation: "softmax",
};

const multiclassTraining = {
  ...DEFAULT_TRAINING,
  lossType: "categoricalCrossEntropy" as const,
};

const mockSnapshot: NetworkSnapshot = {
  step: 100,
  epoch: 1,
  weights: [
    [
      [0.1, 0.2],
      [0.3, 0.4],
    ], // Layer 1: 2 neurons, 2 inputs
    [[0.5, 0.6]], // Layer 2: 1 neuron, 2 inputs
  ],
  biases: [[0.1, 0.2], [0.3]],
  trainMetrics: { loss: 0.1, accuracy: 0.9 },
  testMetrics: { loss: 0.12, accuracy: 0.88 },
  outputGrid: [],
  gridSize: 0,
};

describe("codeExport", () => {
    describe("generatePseudocode", () => {
    it("generates pseudocode without snapshot", () => {
      const output = generatePseudocode(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("Neural Network — Pseudocode");
      expect(output).toContain("Architecture: 2 → 2 → 1");
      expect(output).toContain("INPUT features = [x, y]");
      expect(output).not.toContain("Trained weights");
    });

    it("generates pseudocode with snapshot", () => {
      const output = generatePseudocode(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        mockSnapshot,
      );
      expect(output).toContain("Trained weights (step 100)");
      expect(output).toContain(
        "neuron 0: bias=0.1000  weights=[0.1000, 0.2000]",
      );
    });

    it("includes exposed training hyperparameters", () => {
      const output = generatePseudocode(
        mockConfig,
        {
          ...DEFAULT_TRAINING,
          optimizer: "adam",
          lossType: "huber",
          momentum: 0.7,
          gradientClip: 0.5,
          adamBeta1: 0.8,
          adamBeta2: 0.98,
          huberDelta: 0.75,
          lrSchedule: { type: "step", stepSize: 25, gamma: 0.5 },
        },
        DEFAULT_FEATURES,
        null,
      );

      expect(output).not.toContain("momentum =");
      expect(output).toContain("gradient_clip = 0.5");
      expect(output).toContain("adam_beta1 = 0.8");
      expect(output).toContain("adam_beta2 = 0.98");
      expect(output).toContain("huber_delta = 0.75");
      expect(output).toContain("lr_schedule = step(step_size=25, gamma=0.5)");
    });

    it("prints momentum only for the optimizer that uses it", () => {
      const output = generatePseudocode(
        mockConfig,
        { ...DEFAULT_TRAINING, optimizer: "sgdMomentum", momentum: 0.7 },
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("optimizer = SGD+Momentum");
      expect(output).toContain("momentum = 0.7");

      const plainSgd = generatePseudocode(
        mockConfig,
        { ...DEFAULT_TRAINING, optimizer: "sgd" },
        DEFAULT_FEATURES,
        null,
      );
      expect(plainSgd).toContain("optimizer = SGD");
      expect(plainSgd).not.toContain("momentum =");
    });

    it.each(["l1", "l2"] as const)(
      "describes %s regularization in the training block",
      (kind) => {
        const output = generatePseudocode(
          mockConfig,
          {
            ...DEFAULT_TRAINING,
            regularization: kind,
            regularizationRate: 0.01,
          },
          DEFAULT_FEATURES,
          null,
        );
        expect(output).toContain(`regularization = ${kind.toUpperCase()}(rate=0.01)`);
      },
    );

    it("omits the regularization line for unpenalized objectives", () => {
      const output = generatePseudocode(
        mockConfig,
        { ...DEFAULT_TRAINING, regularization: "none", regularizationRate: 0 },
        DEFAULT_FEATURES,
        null,
      );
      expect(output).not.toContain("regularization =");
    });

    it("describes multiclass output and categorical loss without mislabeling it as Huber", () => {
      const output = generatePseudocode(
        multiclassConfig,
        multiclassTraining,
        DEFAULT_FEATURES,
        null,
      );

      expect(output).toContain("Architecture: 2 → 2 → 3");
      expect(output).toContain("activation = Softmax");
      expect(output).toContain("logits[c] = bias[c] + SUM(w[c][j] * hidden[j] for j in prev_layer)");
      expect(output).toContain("prediction = Softmax(logits)");
      expect(output).toContain("loss = Categorical Cross-Entropy");
      expect(output).not.toContain("prediction = Softmax(bias + SUM");
      expect(output).not.toContain("loss = Huber");
    });
  });

  describe("generateNumPy", () => {
    it("round-trips the supplied parameter frame even at a classification boundary", () => {
      const w = [Math.fround(0.50000006), 1e-8];
      const bias = -0.5000001;
      const output = generateNumPy(
        { ...mockConfig, hiddenLayers: [] },
        DEFAULT_TRAINING, DEFAULT_FEATURES,
        { ...mockSnapshot, weights: [[w]], biases: [[bias]] },
      );
      const savedWeights = output.match(/W1 = np.array\(\[\s*\[([^\]]+)\]/)?.[1].split(",").map(Number);
      const savedBias = Number(output.match(/b1 = np.array\(\[([^\]]+)\]/)?.[1]);
      expect(savedWeights).toEqual(w);
      expect(savedBias).toBe(bias);
      // x=[1,1]: six-place rounding yields exactly zero, i.e. the opposite class.
      expect(savedWeights![0] + savedWeights![1] + savedBias).toBeLessThan(0);
    });

    it("generates NumPy code without snapshot", () => {
      const output = generateNumPy(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("import numpy as np");
      expect(output).toContain("def tanh(x):");
      expect(output).toContain("Train the model first");
    });

    it("generates NumPy code with snapshot", () => {
      const output = generateNumPy(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        mockSnapshot,
      );
      expect(output).toContain("W1 = np.array([");
      expect(output).toContain("[0.100000, 0.200000]");
      expect(output).toContain("def predict(x):");
    });

    it("includes correct definition for relu activation", () => {
      const config = { ...mockConfig, activation: "relu" as const };
      const output = generateNumPy(
        config,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("def relu(x):");
      expect(output).toContain("return np.maximum(0, x)");
    });

    it("includes correct definition for sigmoid output activation when hidden is different", () => {
      const config = {
        ...mockConfig,
        activation: "relu" as const,
        outputActivation: "sigmoid" as const,
      };
      const output = generateNumPy(
        config,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("def relu(x):");
      expect(output).toContain("def sigmoid(x):");
      expect(output).toContain("return 1 / (1 + np.exp(-x))  # sigmoid");
    });

    it("does not duplicate activation definition if output and hidden match", () => {
      const config = {
        ...mockConfig,
        activation: "sigmoid" as const,
        outputActivation: "sigmoid" as const,
      };
      const output = generateNumPy(
        config,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("def sigmoid(x):");
      // 'def sigmoid(x):' should appear exactly once
      expect(output.match(/def sigmoid\(x\):/g)?.length).toBe(1);
    });

    it("handles linear output activation gracefully", () => {
      const config = {
        ...mockConfig,
        activation: "relu" as const,
        outputActivation: "linear" as const,
      };
      const output = generateNumPy(
        config,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        mockSnapshot,
      );
      // It should define relu
      expect(output).toContain("def relu(x):");
      // It should NOT define linear as a standalone func since we don't define linear explicitly for outAct if it's 'linear' unless it's main act
      // Actually let's check what it does for the prediction code
      // The code has: const actFn = isOutput ? (outAct === 'linear' ? '' : outAct) : act;
      expect(output).toContain("h = W2 @ h + b2\n"); // No activation applied
    });

    it("handles 0 hidden layers correctly", () => {
      const config = { ...mockConfig, hiddenLayers: [] };
      const snapshot: NetworkSnapshot = {
        ...mockSnapshot,
        weights: [[[0.1, 0.2]]], // Layer 1 (Output): 1 neuron, 2 inputs
        biases: [[0.3]],
      };
      const output = generateNumPy(
        config,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        snapshot,
      );

      // Check architecture string
      expect(output).toContain("Neural Network: 2 → 1");

      // Should apply output activation directly
      expect(output).toContain("h = sigmoid(W1 @ h + b1)");
    });

    it("keeps the fixed six-decimal form for weights it represents exactly", () => {
      const output = generateNumPy(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        mockSnapshot,
      );
      expect(output).toContain(
        "W1 = np.array([\n    [0.100000, 0.200000],\n    [0.300000, 0.400000],\n])",
      );
      expect(output).toContain("b1 = np.array([0.100000, 0.200000])");
    });

    it("maps feature flags to the correct feature string", () => {
      const features: FeatureFlags = {
        x: true,
        y: true,
        xSquared: true,
        ySquared: false,
        xy: true,
        sinX: false,
        sinY: false,
        cosX: false,
        cosY: false,
      };
      const output = generateNumPy(
        mockConfig,
        DEFAULT_TRAINING,
        features,
        null,
      );
      expect(output).toContain("Features: [x, y, x², x·y]");
    });

    it("emits a real softmax helper for multiclass NumPy export", () => {
      const snapshot: NetworkSnapshot = {
        ...mockSnapshot,
        weights: [
          mockSnapshot.weights[0],
          [
            [0.5, 0.6],
            [0.7, 0.8],
            [0.9, 1.0],
          ],
        ],
        biases: [mockSnapshot.biases[0], [0.1, 0.2, 0.3]],
      };
      const output = generateNumPy(
        multiclassConfig,
        multiclassTraining,
        DEFAULT_FEATURES,
        snapshot,
      );

      expect(output).toContain("def softmax(x):");
      expect(output).toContain("e = np.exp(x - np.max(x))");
      expect(output).toContain("return e / np.sum(e)");
      expect(output).toContain("h = softmax(W2 @ h + b2)");
      expect(output).not.toContain("return 1 / (1 + np.exp(-x))  # sigmoid");
    });
  });

  describe("generateTFJS", () => {
    it("generates TFJS code without snapshot", () => {
      const output = generateTFJS(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );
      expect(output).toContain("import * as tf from '@tensorflow/tfjs'");
      expect(output).toContain("model.add(tf.layers.dense");
      expect(output).toContain("loss: 'binaryCrossentropy'");
      expect(output).not.toContain("Load trained weights");
    });

    it("generates TFJS code with snapshot", () => {
      const output = generateTFJS(
        mockConfig,
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        mockSnapshot,
      );
      expect(output).toContain("Load trained weights");
      expect(output).toContain("Layer 1: 2×2, bias: 2");
    });

    it("uses adjustable optimizer hyperparameters in TFJS output", () => {
      const output = generateTFJS(
        mockConfig,
        {
          ...DEFAULT_TRAINING,
          optimizer: "adam",
          adamBeta1: 0.8,
          adamBeta2: 0.98,
        },
        DEFAULT_FEATURES,
        null,
      );

      expect(output).toContain("tf.train.adam(0.03, 0.8, 0.98, 1e-8)");
    });

    it("threads a recipe-tuned Adam epsilon and Huber delta through TFJS output", () => {
      const output = generateTFJS(
        mockConfig,
        {
          ...DEFAULT_TRAINING,
          optimizer: "adam",
          adamEps: 3e-7,
          lossType: "huber",
          huberDelta: 2.25,
        },
        DEFAULT_FEATURES,
        null,
      );

      expect(output).toContain("tf.train.adam(0.03, 0.9, 0.999, 3e-7)");
      expect(output).toContain("const huberDelta = 2.25;");
      expect(output).toContain(
        "loss: (yTrue, yPred) => tf.losses.huberLoss(yTrue, yPred, undefined, huberDelta),",
      );
      expect(output).not.toContain("lessEqual(");
      expect(output).not.toContain(".where(");
      expect(output).toContain("metrics: ['mae']");
      expect(output).not.toContain("metrics: ['accuracy']");
      expect(output).not.toContain("loss: 'huberLoss'");
    });

    it("reports absolute error for regression and accuracy for classifiers", () => {
      const mse = generateTFJS(
        { ...mockConfig, outputActivation: "linear" },
        { ...DEFAULT_TRAINING, lossType: "mse" },
        DEFAULT_FEATURES, null,
      );
      expect(mse).toContain("metrics: ['mae']");
      expect(mse).toContain("loss: 'meanSquaredError'");
      expect(mse).not.toContain("huberLoss");
      expect(generateTFJS(
        mockConfig, { ...DEFAULT_TRAINING, lossType: "crossEntropy" }, DEFAULT_FEATURES, null,
      )).toContain("metrics: ['accuracy']");
      expect(generateTFJS(
        multiclassConfig, multiclassTraining, DEFAULT_FEATURES, null,
      )).toContain("metrics: ['accuracy']");
    });

    it("emits LeakyReLU as a separate layer TensorFlow.js supports", () => {
      const output = generateTFJS(
        { ...mockConfig, activation: "leakyRelu" as const },
        DEFAULT_TRAINING,
        DEFAULT_FEATURES,
        null,
      );

      expect(output).toContain("activation: 'linear'");
      expect(output).toContain("model.add(tf.layers.leakyReLU({ alpha: 0.01 }));");
      expect(output).not.toContain("activation: 'leakyRelu'");
    });

    it.each(["l1", "l2"] as const)(
      "adds %s kernel regularizers to every dense layer in TFJS output",
      (kind) => {
        const output = generateTFJS(
          mockConfig,
          {
            ...DEFAULT_TRAINING,
            regularization: kind,
            regularizationRate: 0.01,
          },
          DEFAULT_FEATURES,
          null,
        );
        const expected = kind === "l2"
          ? "tf.regularizers.l2({ l2: 0.005 })"
          : "tf.regularizers.l1({ l1: 0.01 })";
        // Hidden layer + output layer both carry the penalty.
        expect(output.match(new RegExp(expected.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "g"))).toHaveLength(2);
      },
    );

    it.each([0.001, 0.1, 1])(
      "preserves the engine's L2 penalty and gradient for coefficient %s",
      (coefficient) => {
        const output = generateTFJS(
          mockConfig,
          { ...DEFAULT_TRAINING, regularization: "l2", regularizationRate: coefficient },
          DEFAULT_FEATURES,
          null,
        );
        const regularizers = [...output.matchAll(/tf\.regularizers\.l2\(\{ l2: ([\d.e+-]+) \}\)/g)];
        expect(regularizers).toHaveLength(mockConfig.hiddenLayers.length + 1);
        const weights = [2, -3, 0];
        for (const match of regularizers) {
          const exportedCoefficient = Number(match[1]);
          // TF.js L2 is coefficient * sum(w²), without the engine's 1/2 factor.
          expect(exportedCoefficient * weights.reduce((sum, weight) => sum + weight ** 2, 0))
            .toBeCloseTo(l2Penalty(weights, coefficient), 12);
          const expectedGradient = l2PenaltyGradient(weights, coefficient);
          weights.forEach((weight, index) => {
            expect(2 * exportedCoefficient * weight).toBeCloseTo(expectedGradient[index], 12);
          });
        }
      },
    );

    it("omits kernel regularizers for unpenalized TFJS objectives", () => {
      const output = generateTFJS(
        mockConfig,
        { ...DEFAULT_TRAINING, regularization: "none", regularizationRate: 0 },
        DEFAULT_FEATURES,
        null,
      );
      expect(output).not.toContain("kernelRegularizer");
    });

    it("maps categorical cross-entropy for multiclass TFJS export", () => {
      const output = generateTFJS(
        multiclassConfig,
        multiclassTraining,
        DEFAULT_FEATURES,
        null,
      );

      expect(output).toContain("units: 3");
      expect(output).toContain("activation: 'softmax'");
      expect(output).toContain("loss: 'categoricalCrossentropy'");
      expect(output).not.toContain("loss: 'meanSquaredError'");
    });
  });
});
