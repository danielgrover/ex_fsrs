defmodule ExFsrs.Optimizer.LossTest do
  use ExUnit.Case, async: true

  alias ExFsrs.Optimizer.Loss

  defp f64(value), do: Nx.tensor(value, type: :f64)

  defp loss_and_gradient(prediction, label) do
    {loss, gradient} =
      Nx.Defn.value_and_grad(f64(prediction), &Loss.binary_cross_entropy(&1, f64(label)))

    {Nx.to_number(loss), Nx.to_number(gradient)}
  end

  test "is cross-entropy, with its gradient" do
    {loss, gradient} = loss_and_gradient(0.8, 1.0)
    assert_in_delta loss, -:math.log(0.8), 1.0e-12
    assert_in_delta gradient, -1 / 0.8, 1.0e-12

    {loss, gradient} = loss_and_gradient(0.8, 0.0)
    assert_in_delta loss, -:math.log(0.2), 1.0e-12
    assert_in_delta gradient, 1 / 0.2, 1.0e-12
  end

  # Reached when stability is astronomically large. An infinite gradient here
  # turns every parameter into NaN.
  test "a certain prediction has torch's clamped loss and a finite gradient" do
    for {prediction, label, expected, slope} <- [
          {1.0, 1.0, 0, 0},
          {0.0, 0.0, 0, 0},
          {1.0, 0.0, 100, 200},
          {0.0, 1.0, 100, -200}
        ] do
      {loss, gradient} = loss_and_gradient(prediction, label)

      assert loss == expected
      assert gradient == slope
    end
  end
end
