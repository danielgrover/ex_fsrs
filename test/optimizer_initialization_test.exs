defmodule ExFsrs.Optimizer.InitializationTest do
  @moduledoc """
  Checks the initial-stability fit against constructed data whose answer is
  known, and against the invariants `fsrs-optimizer` enforces.

  The curve fit itself was cross-checked against `scipy.optimize.minimize` on
  buckets exported from real collections: 16 of 16 rating fits agreed to within
  6.9e-16 relative loss. That check needs Python and the gated dataset, so what
  is asserted here is the property it established — that the search finds the
  true minimum — using data generated from a known stability.
  """
  use ExUnit.Case, async: true

  alias ExFsrs.Optimizer.Data
  alias ExFsrs.Optimizer.Initialization

  @defaults ExFsrs.Scheduler.new().parameters

  # Cards whose first review has `rating`, each followed by a review after
  # `delta_t` days that either succeeded or lapsed.
  defp cards(rating, outcomes) do
    outcomes
    |> Enum.with_index()
    |> Enum.map(fn {{delta_t, recalled?}, index} ->
      {index,
       [
         %Data.Review{rating: rating, elapsed_days: -1, label: 1.0, counts_for_loss?: false},
         %Data.Review{
           rating: if(recalled?, do: 3, else: 1),
           elapsed_days: delta_t,
           label: if(recalled?, do: 1.0, else: 0.0),
           counts_for_loss?: delta_t > 0
         }
       ]}
    end)
  end

  describe "observations" do
    test "takes one per card, from its first long-term review" do
      sequences = [
        {1,
         [
           %Data.Review{rating: 3, elapsed_days: -1, label: 1.0, counts_for_loss?: false},
           # same-day: not the observation
           %Data.Review{rating: 1, elapsed_days: 0, label: 0.0, counts_for_loss?: false},
           %Data.Review{rating: 3, elapsed_days: 5, label: 1.0, counts_for_loss?: true},
           # only the first long-term review counts
           %Data.Review{rating: 1, elapsed_days: 9, label: 0.0, counts_for_loss?: true}
         ]}
      ]

      assert Initialization.observations(sequences) == [{3, 5, 1.0}]
    end

    test "ignores cards that never got a long-term review" do
      sequences = [
        {1,
         [
           %Data.Review{rating: 3, elapsed_days: -1, label: 1.0, counts_for_loss?: false},
           %Data.Review{rating: 3, elapsed_days: 0, label: 1.0, counts_for_loss?: false}
         ]}
      ]

      assert Initialization.observations(sequences) == []
    end
  end

  describe "buckets" do
    test "group by interval and smooth toward the average" do
      observations = [{3, 5, 1.0}, {3, 5, 1.0}, {3, 5, 0.0}, {3, 10, 1.0}]

      assert [{5, five, 3}, {10, ten, 1}] = Initialization.buckets(observations, 0.9)

      # Raw means are 2/3 and 1/1; each is pulled toward 0.9 by one
      # pseudo-observation, so the sparser bucket moves further.
      assert_in_delta five, (2 / 3 * 3 + 0.9) / 4, 1.0e-12
      assert_in_delta ten, (1.0 + 0.9) / 2, 1.0e-12
    end
  end

  describe "fit_stability" do
    test "recovers the stability that generated the data" do
      # Build buckets straight from the forgetting curve at a known stability,
      # with enough weight that the L1 pull toward the default is negligible.
      for true_stability <- [0.5, 2.0, 7.5, 30.0] do
        buckets =
          for delta_t <- [1, 2, 3, 5, 8, 13, 21, 34] do
            {delta_t, Initialization.retrievability(delta_t, true_stability), 10_000}
          end

        fitted = Initialization.fit_stability(buckets, true_stability)

        assert_in_delta fitted, true_stability, true_stability * 1.0e-4
      end
    end

    test "finds a lower loss than the default it starts from" do
      buckets =
        for delta_t <- [1, 3, 7, 14],
            do: {delta_t, Initialization.retrievability(delta_t, 9.0), 500}

      default = 2.3065
      fitted = Initialization.fit_stability(buckets, default)

      assert Initialization.loss(fitted, buckets, default) <
               Initialization.loss(default, buckets, default)
    end

    test "is pulled toward the default it is given" do
      # The L1 term does not override the data — a single 50%-recall observation
      # at five days really does imply a low stability — but it does bias the
      # answer toward the default, which is its purpose on thin data.
      buckets = [{5, 0.5, 1}]

      toward_low = Initialization.fit_stability(buckets, 0.001)
      toward_high = Initialization.fit_stability(buckets, 100.0)

      assert toward_high > toward_low

      # And with heavy data the pull is negligible: both land on the same fit.
      heavy = [{5, 0.5, 100_000}]

      assert_in_delta Initialization.fit_stability(heavy, 0.001),
                      Initialization.fit_stability(heavy, 100.0),
                      1.0e-3
    end
  end

  describe "initial_stability" do
    test "returns four values, ordered and within bounds" do
      sequences =
        cards(1, for(i <- 1..40, do: {rem(i, 5) + 1, rem(i, 3) != 0})) ++
          cards(3, for(i <- 1..60, do: {rem(i, 9) + 3, rem(i, 7) != 0})) ++
          cards(4, for(i <- 1..50, do: {rem(i, 12) + 8, rem(i, 11) != 0}))

      fitted = Initialization.initial_stability(sequences, @defaults)

      assert [_, _, _, _] = fitted
      assert fitted == Enum.sort(fitted), "expected non-decreasing, got #{inspect(fitted)}"

      for value <- fitted do
        assert value >= 0.001 and value <= 100.0
      end
    end

    test "an easier rating never yields lower stability than a harder one" do
      # Rating 1 is given long successful intervals and rating 4 short failures,
      # which fits an order the monotonicity rule has to correct.
      sequences =
        cards(1, for(i <- 1..200, do: {20 + rem(i, 5), true})) ++
          cards(4, for(_i <- 1..10, do: {1, false}))

      fitted = Initialization.initial_stability(sequences, @defaults)

      assert fitted == Enum.sort(fitted), "expected non-decreasing, got #{inspect(fitted)}"
    end

    # Searching for the lowest loss anywhere finds 0.05 for that one card, and
    # keeping the ratings in order then pulls the others about.
    test "one failed card does not move a rating off its default" do
      good = cards(3, for(i <- 1..600, do: {rem(i, 4) + 1, rem(i, 10) != 0}))

      assert [_, _, _, 8.2956] =
               Initialization.initial_stability(good ++ cards(4, [{8, false}]), @defaults)
    end

    # fsrs-rs #477: Easy pulls Good down, which only then falls below Hard.
    test "keeps correcting pairs until every rating is in order" do
      sequences =
        cards(2, for(i <- 1..200, do: {4, rem(i, 8) != 0})) ++
          cards(3, for(i <- 1..100, do: {8, rem(i, 12) != 0})) ++
          cards(4, for(i <- 1..100, do: {4, rem(i, 2) != 0}))

      assert [again, again, again, again] =
               Initialization.initial_stability(sequences, @defaults)

      assert again > 1.0
    end

    # The formulas are fsrs-optimizer's, one pair at a time.
    test "fills in the two ratings never used from the two that were" do
      {w1, w2} = {0.41, 0.54}
      both = w1 + w2 - w1 * w2
      mix = fn a, b, x -> :math.pow(a, x) * :math.pow(b, 1 - x) end

      reference = %{
        {1, 2} => fn [a, b, _, _] ->
          c = mix.(b, a, 1 / (1 - w1))
          [a, b, c, mix.(c, b, 1 / w2)]
        end,
        {1, 3} => fn [a, _, c, _] ->
          b = mix.(a, c, w1)
          [a, b, c, mix.(c, b, 1 / w2)]
        end,
        {1, 4} => fn [a, _, _, d] -> [a, mix.(a, d, w1 / both), mix.(d, a, w2 / both), d] end,
        {2, 3} => fn [_, b, c, _] -> [mix.(b, c, 1 / w1), b, c, mix.(c, b, 1 / w2)] end,
        {2, 4} => fn [_, b, _, d] ->
          c = mix.(d, b, w2)
          [mix.(b, c, 1 / w1), b, c, d]
        end,
        {3, 4} => fn [_, _, c, d] ->
          b = mix.(c, d, 1 / (1 - w2))
          [mix.(b, c, 1 / w1), b, c, d]
        end
      }

      for {{low, high}, expected} <- reference do
        sequences =
          cards(low, for(i <- 1..100, do: {2, rem(i, 8) != 0})) ++
            cards(high, for(i <- 1..100, do: {4, rem(i, 10) != 0}))

        fitted = Initialization.initial_stability(sequences, @defaults)

        assert fitted == Enum.uniq(fitted), "#{low} and #{high}: #{inspect(fitted)}"

        for {actual, wanted} <- Enum.zip(fitted, expected.(fitted)) do
          assert_in_delta actual, wanted, wanted * 1.0e-12, "#{low} and #{high}"
        end
      end
    end

    test "smooths toward the pass rate of every scored review, not only first ones" do
      sequences = cards(3, for(i <- 1..30, do: {rem(i, 5) + 1, rem(i, 3) != 0}))
      later = %Data.Review{rating: 3, elapsed_days: 9, label: 1.0, counts_for_loss?: true}
      with_later = for {id, reviews} <- sequences, do: {id, reviews ++ [later, later]}

      [_, _, good, _] = Initialization.initial_stability(sequences, @defaults)
      [_, _, higher, _] = Initialization.initial_stability(with_later, @defaults)

      assert higher > good
    end

    test "falls back to the defaults with no usable observations" do
      sequences = [
        {1, [%Data.Review{rating: 3, elapsed_days: -1, label: 1.0, counts_for_loss?: false}]}
      ]

      assert Initialization.initial_stability(sequences, @defaults) == Enum.take(@defaults, 4)
    end

    test "scales the defaults when only one rating was ever used" do
      sequences = cards(3, for(i <- 1..80, do: {rem(i, 7) + 2, rem(i, 4) != 0}))

      fitted = Initialization.initial_stability(sequences, @defaults)
      ratios = Enum.zip(fitted, Enum.take(@defaults, 4)) |> Enum.map(fn {a, b} -> a / b end)

      # Every rating keeps its default ratio to the one that was observed.
      assert Enum.max(ratios) - Enum.min(ratios) < 1.0e-9
    end
  end
end
