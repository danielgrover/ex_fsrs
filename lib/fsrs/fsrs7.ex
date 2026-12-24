defmodule ExFsrs.FSRS7 do
  @moduledoc """
  The FSRS-7 memory model: how a review changes a card's memory, how likely the
  card is to be recalled, and how long until that falls to a target.

  Most callers want it through a scheduler, which uses this model when it is
  given 34 weights and FSRS-6 otherwise:

      ExFsrs.Scheduler.new(parameters: ExFsrs.FSRS7.default_parameters())

  ## What differs from FSRS-6

    * **Two stabilities.** `stability` is the slow trace and `stability_fast`
      the fast one. Recall is a weighted mix of the two forgetting curves.
    * **Real elapsed time.** Elapsed days are fractional, so a review 23 hours
      later is 0.96 days later. There is no separate same-day formula.
    * **`stability` is not the 90% interval.** Neither trace alone says when
      recall reaches 90%. Ask `next_interval/3`, which solves for it.

  Memory computed by one model means nothing to the other. To move a card
  between them, replay its history with `ExFsrs.Scheduler.reschedule_card/3`.

  The formulas follow `fsrs-rs` 7.0.0 (`model_v7.rs`) and `ts-fsrs` 6. The
  optimizer does not fit these weights; `ExFsrs.Optimizer` is FSRS-6 only.
  """

  @typedoc "What the model remembers about a card. An `ExFsrs` card it has reviewed is one."
  @type memory :: %{
          :stability => float(),
          :stability_fast => float(),
          :difficulty => float(),
          optional(atom()) => term()
        }

  @stability_min 0.0001
  @stability_max 36_500.0
  @decay_min 0.01
  @decay_max 0.95
  @parameter_count 34

  # The first index of each trace's block of eight stability weights.
  @slow 7
  @fast 15

  @shortest_interval 1 / 86_400
  @retention_min 0.0001
  @retention_max 0.9999

  @default_parameters [
    # w[0..3]: initial stability after a first rating of Again, Hard, Good, Easy
    0.1104,
    2.2395,
    3.9221,
    11.7841,
    # w[4..6]: initial difficulty, its scaling per rating, change per review
    6.1686,
    0.6457,
    3.6807,
    # w[7..14]: slow stability. Increase, stability decay, retrievability
    # sensitivity; post-lapse multiplier, stability power, retrievability
    # sensitivity; Hard penalty; Easy bonus
    1.9795,
    0.0,
    1.3826,
    0.7024,
    0.5999,
    0.8146,
    0.6398,
    1.0,
    # w[15..22]: fast stability, in the same order
    1.3207,
    0.6707,
    3.8668,
    0.4416,
    0.0934,
    1.8631,
    0.6162,
    1.0869,
    # w[23..24]: decay of the fast and slow curves
    0.1567,
    0.0801,
    # w[25..26]: recall of the fast and slow curves at one stability
    0.2421,
    0.9464,
    # w[27..28]: weight of the fast and slow curves
    0.1433,
    0.7145,
    # w[29..30]: how those weights follow stability
    0.0,
    0.5667,
    # w[31..32]: how the slow weight and slow curve follow difficulty
    0.3734,
    0.5333,
    # w[33]: how the fast decay follows fast stability
    0.3048
  ]

  @doc "The 34 published FSRS-7 weights."
  @spec default_parameters() :: [float()]
  def default_parameters, do: @default_parameters

  @doc false
  def parameter_count, do: @parameter_count

  @doc """
  The memory after a review.

  `memory` is `nil` for a first review. `elapsed_days` is the time since the
  previous one, in fractional days; below zero counts as zero.
  """
  @spec next_memory([float()], memory() | nil, number(), ExFsrs.rating()) :: memory()
  def next_memory(parameters, nil, _elapsed_days, rating) do
    w = List.to_tuple(parameters)
    grade = grade(rating)
    stability = elem(w, grade - 1)

    memory(stability, stability * 0.8, initial_difficulty(w, grade))
  end

  def next_memory(parameters, memory, elapsed_days, rating) do
    w = List.to_tuple(parameters)
    %{stability: slow, stability_fast: fast, difficulty: difficulty} = clamp_memory(memory)
    recall = retrievability(parameters, memory, elapsed_days)
    {fast_recall, _slope} = trace(fast_curve(w, fast), max(elapsed_days, 0))

    next_slow = next_stability(w, @slow, slow, difficulty, recall, rating)
    next_fast = next_stability(w, @fast, fast, difficulty, fast_recall, rating)

    # A lapse never leaves the fast trace above where a first review puts it.
    next_fast = if rating == :again, do: min(next_fast, next_slow * 0.8), else: next_fast

    memory(next_slow, next_fast, next_difficulty(w, difficulty, recall, rating))
  end

  @doc """
  The probability of recall `elapsed_days` after the last review.

  Always strictly between 0 and 1: just under 1 the moment after a review.
  """
  @spec retrievability([float()], memory(), number()) :: float()
  def retrievability(parameters, memory, elapsed_days) do
    {recall, _slope} = parameters |> List.to_tuple() |> curve(memory) |> recall_at(elapsed_days)
    recall
  end

  @doc """
  Days until recall falls to `desired_retention`, as a fraction.

  This can be seconds: the default weights give about three after a first
  Again. `ExFsrs.Scheduler.next_interval/2` rounds it to whole days, at least 1.
  A retention of 0.9999 or more gives `0.0`.
  """
  @spec next_interval([float()], memory(), float()) :: float()
  def next_interval(_parameters, _memory, desired_retention)
      when desired_retention >= @retention_max,
      do: 0.0

  def next_interval(parameters, memory, desired_retention) do
    target = max(desired_retention, @retention_min)
    curve = parameters |> List.to_tuple() |> curve(memory)
    %{stability: slow, stability_fast: fast} = clamp_memory(memory)
    longest = max(slow, fast)

    days = newton(curve, target, :math.log(longest), 7)
    {recall, _slope} = recall_at(curve, days)

    if abs(recall - target) <= 1.0e-3,
      do: days,
      else: bisect(curve, target, 0.0, bracket(curve, target, max(longest, 1.0)), 50)
  end

  # --- Solving for the interval ------------------------------------------------

  # The mixed curve has no inverse, so this finds the interval by Newton's method
  # on the logarithm of time, where the curve is close to straight.
  defp newton(_curve, _target, log_days, 0), do: min(:math.exp(log_days), @stability_max)

  defp newton(curve, target, log_days, steps) do
    days = log_days |> :math.exp() |> clamp(@shortest_interval, @stability_max)
    {recall, slope} = recall_at(curve, days)
    step = clamp((recall - target) / min(slope * days, -1.0e-12), -4.0, 4.0)

    newton(curve, target, :math.log(days) - step, steps - 1)
  end

  # For the rare curve too flat for Newton to settle on.
  defp bracket(curve, target, days) do
    {recall, _slope} = recall_at(curve, days)

    if recall > target and days < @stability_max,
      do: bracket(curve, target, min(days * 2, @stability_max)),
      else: days
  end

  defp bisect(_curve, _target, low, high, 0), do: (low + high) / 2

  defp bisect(curve, target, low, high, steps) do
    middle = (low + high) / 2
    {recall, _slope} = recall_at(curve, middle)

    if recall > target,
      do: bisect(curve, target, middle, high, steps - 1),
      else: bisect(curve, target, low, middle, steps - 1)
  end

  # --- Forgetting curve --------------------------------------------------------

  # Everything about the curve that does not depend on time, so that solving for
  # an interval works it out once.
  defp curve(w, memory) do
    %{stability: slow, stability_fast: fast, difficulty: difficulty} = clamp_memory(memory)
    ease = difficulty - 5

    decay = -clamp(elem(w, 24), @decay_min, @decay_max)

    scale =
      (:math.pow(elem(w, 26), 1 / decay) - 1) * :math.exp(ease * (elem(w, 32) - 0.3)) / slow

    fast_weight = elem(w, 27) * :math.pow(fast, -elem(w, 29))

    slow_weight =
      elem(w, 28) * :math.pow(slow, elem(w, 30)) * :math.exp(ease * (elem(w, 31) - 0.5))

    %{
      fast: fast_curve(w, fast),
      slow: {decay, scale},
      fast_share: fast_weight / (fast_weight + slow_weight)
    }
  end

  defp fast_curve(w, stability) do
    decay = -clamp(elem(w, 23) * :math.pow(stability, elem(w, 33) - 0.3), @decay_min, @decay_max)
    scale = (:math.exp(min(:math.log(elem(w, 25)) / decay, 60.0)) - 1) / stability

    {decay, scale}
  end

  # Recall on the mixed curve, and its slope per day. The scaling keeps recall off
  # exactly 0 and 1.
  defp recall_at(%{fast: fast, slow: slow, fast_share: share}, elapsed_days) do
    days = max(elapsed_days, 0)
    {fast_recall, fast_slope} = trace(fast, days)
    {slow_recall, slow_slope} = trace(slow, days)

    {(share * fast_recall + (1 - share) * slow_recall) * (1 - 2.0e-5) + 1.0e-5,
     (share * fast_slope + (1 - share) * slow_slope) * (1 - 2.0e-5)}
  end

  defp trace({decay, scale}, days) do
    base = 1 + scale * days
    recall = :math.pow(base, decay)

    {recall, decay * scale * recall / base}
  end

  # --- Memory updates ----------------------------------------------------------

  # Both traces grow and lapse by the same formula, each with its own weights. A
  # lapse never raises stability and a success never lowers it.
  defp next_stability(w, first, stability, difficulty, recall, rating) do
    lapsed =
      elem(w, first + 3) *
        (:math.pow(stability + 1, elem(w, first + 4)) - 1) *
        :math.exp((1 - recall) * elem(w, first + 5))

    if rating == :again do
      min(stability, lapsed)
    else
      increase =
        :math.exp(elem(w, first) - 1.5) *
          (11 - difficulty) *
          :math.pow(stability, -elem(w, first + 1)) *
          (:math.exp((1 - recall) * elem(w, first + 2)) - 1) *
          rating_factor(w, first, rating)

      stability * (1 + increase)
    end
  end

  defp rating_factor(w, first, :hard), do: elem(w, first + 6)
  defp rating_factor(_w, _first, :good), do: 1.0
  defp rating_factor(w, first, :easy), do: elem(w, first + 7)

  defp initial_difficulty(w, grade), do: elem(w, 4) - :math.exp(elem(w, 5) * (grade - 1)) + 1

  # A lapse on a card that was nearly forgotten says little about its difficulty,
  # so it counts for less.
  defp next_difficulty(w, difficulty, recall, rating) do
    surprise = if rating == :again, do: recall + 0.1, else: 1.0
    delta = -elem(w, 6) * (grade(rating) - 3) * surprise

    0.01 * initial_difficulty(w, 4) + 0.99 * (difficulty + (10 - difficulty) * delta / 9)
  end

  defp grade(:again), do: 1
  defp grade(:hard), do: 2
  defp grade(:good), do: 3
  defp grade(:easy), do: 4

  defp memory(slow, fast, difficulty) do
    %{
      stability: clamp(slow, @stability_min, @stability_max),
      stability_fast: clamp(fast, @stability_min, @stability_max),
      difficulty: clamp(difficulty, 1.0, 10.0)
    }
  end

  # `nil` sorts above every number, so unchecked it would clamp to the maximum.
  defp clamp_memory(%{stability: slow, stability_fast: fast, difficulty: difficulty})
       when is_number(slow) and is_number(fast) and is_number(difficulty) do
    memory(slow, fast, difficulty)
  end

  defp clamp_memory(memory) do
    raise ArgumentError,
          "not the memory of a card reviewed with FSRS-7: " <>
            inspect(Map.take(memory, [:stability, :stability_fast, :difficulty]))
  end

  defp clamp(value, low, high), do: value |> max(low) |> min(high)
end
