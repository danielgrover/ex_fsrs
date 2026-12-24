defmodule ExFsrs.Optimizer.Initialization do
  @moduledoc """
  Fits the initial-stability parameters `w[0..3]` from review history.

  `w[0..3]` are the stability a card gets after its very first review, one per
  rating. py-fsrs leaves them at the defaults and lets gradient descent move
  them; `fsrs-optimizer` and `fsrs-rs` instead measure them, which is the single
  largest accuracy difference between those implementations and ours.

  The measurement is a forgetting curve fit. Group every card by the rating of
  its first review, look at how many were still recalled after each interval,
  and find the stability whose curve best explains those outcomes.

  Needs no `Nx` — the fit is one-dimensional and bounded, so a direct search
  beats autodiff here.

  ## What counts as an observation

  A card contributes one observation: its first rating, and the outcome of its
  first *long-term* review — the first review at least a day later. Same-day
  reviews are excluded because the forgetting curve is not what governs them.

  `fsrs-optimizer` derives this from its own preprocessing pipeline; this is
  `fsrs-rs`'s definition, which says the same thing without depending on that
  pipeline.
  """

  # The forgetting curve used for the fit is the FSRS-6 default, not the trained
  # w[20]: this runs before there is anything trained.
  @decay -0.1542
  @stability_min 0.001
  @stability_max 100.0

  # Pulls the fit toward the default so a rating with thin data cannot wander.
  @l1_scale 16.0

  # Interpolation weights for filling in a rating the user never pressed.
  @w1 0.41
  @w2 0.54

  @doc """
  Fitted `w[0..3]` for the given sequences, or the defaults where data is thin.

  Returns the four initial-stability parameters, ready to be spliced over the
  first four entries of a parameter list.
  """
  def initial_stability(sequences, defaults) do
    observations = observations(sequences)
    average_recall = average_recall(sequences)

    fitted =
      observations
      |> Enum.group_by(fn {rating, _delta_t, _recalled} -> rating end)
      |> Map.new(fn {rating, rating_observations} ->
        {rating, fit_rating(rating_observations, average_recall, Enum.at(defaults, rating - 1))}
      end)

    fitted
    |> enforce_monotonicity()
    |> fill_missing(defaults)
    |> Enum.map(&clamp/1)
  end

  @doc """
  One `{first_rating, delta_t, recalled?}` per card that has a long-term review.

  Exposed so the bucketing can be checked independently of the curve fit.
  """
  def observations(sequences) do
    Enum.flat_map(sequences, fn {_card_id, reviews} -> observation(reviews) end)
  end

  defp observation([first | rest]) do
    case Enum.find(rest, & &1.counts_for_loss?) do
      nil -> []
      review -> [{first.rating, review.elapsed_days, review.label}]
    end
  end

  defp observation([]), do: []

  # The pass rate over every scored review, used to smooth thinly-populated
  # intervals. Not the pass rate of the observations: a card's first long-term
  # review is recalled less often than its later ones.
  defp average_recall(sequences) do
    labels =
      for {_card_id, reviews} <- sequences, review <- reviews, review.counts_for_loss? do
        review.label
      end

    if labels == [], do: 0.9, else: Enum.sum(labels) / Enum.count(labels)
  end

  @doc """
  Interval buckets for one rating: `{delta_t, smoothed_recall, count}`.

  Each interval's raw pass rate is smoothed toward the collection's average by
  one pseudo-observation — Laplace smoothing — so an interval seen twice does
  not carry the same weight as one seen two hundred times.
  """
  def buckets(rating_observations, average_recall) do
    rating_observations
    |> Enum.group_by(
      fn {_rating, delta_t, _label} -> delta_t end,
      fn {_rating, _delta_t, label} -> label end
    )
    |> Enum.sort_by(fn {delta_t, _labels} -> delta_t end)
    |> Enum.map(fn {delta_t, labels} ->
      count = Enum.count(labels)
      mean = Enum.sum(labels) / count

      {delta_t, (mean * count + average_recall) / (count + 1), count}
    end)
  end

  defp fit_rating(rating_observations, average_recall, default) do
    buckets = buckets(rating_observations, average_recall)
    count = Enum.sum(Enum.map(buckets, fn {_t, _recall, n} -> n end))

    {fit_stability(buckets, default), count}
  end

  @doc """
  The stability whose forgetting curve best fits these buckets.

  The raw fit for one rating, before monotonicity across ratings is applied.
  Exposed so the fit can be checked against a reference optimizer on identical
  buckets, independently of the ordering rules layered on top.
  """
  def fit_stability(buckets, default) do
    minimize(buckets, default)
  end

  @doc """
  Weighted log-loss of a candidate stability against the observed buckets.

  The `|s - default| / 16` term is `fsrs-optimizer`'s: it keeps a rating with
  few observations near its default rather than letting one sparse interval
  dictate the answer.
  """
  def loss(stability, buckets, default) do
    log_loss =
      Enum.reduce(buckets, 0.0, fn {delta_t, recall, count}, total ->
        predicted = retrievability(delta_t, stability)

        total +
          -(recall * :math.log(predicted) + (1 - recall) * :math.log(1 - predicted)) * count
      end)

    log_loss + abs(stability - default) / @l1_scale
  end

  @doc "Probability of recall after `delta_t` days at the given stability."
  def retrievability(delta_t, stability) do
    factor = :math.pow(0.9, 1 / @decay) - 1

    :math.pow(1 + factor * delta_t / stability, @decay)
  end

  # The minimum of `loss/3`, found as `fsrs-rs` finds it. The pull toward the
  # default has a constant slope, so where the data pulls less than that at the
  # default, the default is the answer. Otherwise the data's slope there says
  # which side to search. Scanning the whole range for the lowest loss instead
  # lets one failed review drag a rating to nearly zero: few observations leave a
  # second minimum there.
  defp minimize(buckets, default) do
    pull = 1 / @l1_scale
    {slope, _curvature} = log_loss_slope(buckets, default)

    cond do
      abs(slope) <= pull -> default
      slope > 0 -> search(buckets, -pull, @stability_min, default, @stability_min)
      true -> search(buckets, pull, default, @stability_max, @stability_max)
    end
  end

  # `far` is the end away from the default: the answer if the loss is still
  # falling when it gets there.
  defp search(buckets, pull, low, high, far) do
    {slope, _curvature} = log_loss_slope(buckets, far)
    start = if far == low, do: high, else: low

    if (far == low and slope + pull >= 0) or (far == high and slope + pull <= 0),
      do: far,
      else: newton(buckets, pull, start, low, high, 80)
  end

  # Newton's method on the slope, falling back to halving the bracket whenever a
  # step would leave it.
  defp newton(_buckets, _pull, stability, _low, _high, 0), do: stability

  defp newton(buckets, pull, stability, low, high, steps) do
    {slope, curvature} = log_loss_slope(buckets, stability)
    slope = slope + pull
    {low, high} = if slope > 0, do: {low, stability}, else: {stability, high}

    step = if curvature > 0, do: stability - slope / curvature, else: low
    next = if step > low and step < high, do: step, else: (low + high) / 2

    if abs(next - stability) <= stability * 1.0e-14,
      do: next,
      else: newton(buckets, pull, next, low, high, steps - 1)
  end

  # First and second derivatives of the log loss with respect to stability.
  defp log_loss_slope(buckets, stability) do
    factor = :math.pow(0.9, 1 / @decay) - 1

    Enum.reduce(buckets, {0.0, 0.0}, fn {delta_t, recall, count}, {slope, curvature} ->
      scaled = delta_t * factor
      predicted = :math.pow(1 + scaled / stability, @decay)
      relative = -@decay * scaled / (stability * (stability + scaled))
      error = (predicted - recall) / (1 - predicted)

      bend =
        (1 - recall) * predicted * :math.pow(relative / (1 - predicted), 2) -
          error * relative * (1 / stability + 1 / (stability + scaled))

      {slope + count * error * relative, curvature + count * bend}
    end)
  end

  # Higher ratings must not produce lower initial stability. Where they do, the
  # rating backed by fewer observations gives way to the better-evidenced one.
  # Fixing one pair can break a pair already checked, so the pass repeats until
  # nothing moves, as fsrs-rs does (#477).
  defp enforce_monotonicity(fitted) do
    pairs = [{1, 2}, {2, 3}, {3, 4}, {1, 3}, {2, 4}, {1, 4}]

    case Enum.reduce(pairs, fitted, &reconcile_pair(&2, &1)) do
      ^fitted -> fitted
      changed -> enforce_monotonicity(changed)
    end
  end

  # If the lower rating fitted higher, the pair collapses onto whichever value
  # more observations back. Pairs with a rating missing are left alone.
  defp reconcile_pair(fitted, {small, big}) do
    case {Map.get(fitted, small), Map.get(fitted, big)} do
      {{small_stability, small_count}, {big_stability, big_count}}
      when small_stability > big_stability and small_count > big_count ->
        Map.put(fitted, big, {small_stability, big_count})

      {{small_stability, small_count}, {big_stability, _big_count}}
      when small_stability > big_stability ->
        Map.put(fitted, small, {big_stability, small_count})

      _ ->
        fitted
    end
  end

  defp fill_missing(fitted, defaults) do
    stabilities = Map.new(fitted, fn {rating, {stability, _count}} -> {rating, stability} end)

    case map_size(stabilities) do
      0 -> Enum.take(defaults, 4)
      4 -> Enum.map(1..4, &stabilities[&1])
      1 -> scale_defaults(stabilities, defaults)
      _ -> interpolate(stabilities) |> then(&Enum.map(1..4, fn r -> &1[r] end))
    end
  end

  # With a single rating observed, the others keep their default ratios.
  defp scale_defaults(stabilities, defaults) do
    [{rating, stability}] = Map.to_list(stabilities)
    factor = stability / Enum.at(defaults, rating - 1)

    defaults |> Enum.take(4) |> Enum.map(&(&1 * factor))
  end

  # Ratings the user never pressed are interpolated from the ones they did,
  # using fsrs-optimizer's weights between adjacent ratings. Each step fills one
  # rating from a pair already known, as `a^x * b^(1 - x)`, and is skipped when
  # the rating is present. In this order any two ratings are enough for all four.
  # Writing it as `b * (a / b)^x` returns equal inputs unchanged.
  defp interpolate(stabilities) do
    stabilities
    |> fill(2, {1, 3}, @w1)
    |> fill(2, {3, 4}, 1 / (1 - @w2))
    |> fill(2, {1, 4}, @w1 / (@w1 + @w2 - @w1 * @w2))
    |> fill(3, {2, 4}, 1 - @w2)
    |> fill(3, {1, 2}, 1 - 1 / (1 - @w1))
    |> fill(1, {2, 3}, 1 / @w1)
    |> fill(4, {2, 3}, 1 - 1 / @w2)
  end

  defp fill(stabilities, rating, {a, b}, exponent) do
    case stabilities do
      %{^rating => _known} ->
        stabilities

      %{^a => from_a, ^b => from_b} ->
        Map.put(stabilities, rating, from_b * :math.pow(from_a / from_b, exponent))

      _pair_unknown ->
        stabilities
    end
  end

  defp clamp(stability), do: stability |> min(@stability_max) |> max(@stability_min)
end
