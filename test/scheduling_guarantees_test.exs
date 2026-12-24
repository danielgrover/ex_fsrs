defmodule ExFsrs.SchedulingGuaranteesTest do
  @moduledoc """
  Behaviour the docs promise that the reference suites leave unpinned: the
  exact fuzz range, storage round trips for every state, what a review log
  holds, and the limits on stability.
  """
  use ExUnit.Case, async: true

  alias ExFsrs.ReviewLog
  alias ExFsrs.Scheduler

  @now ~U[2026-01-01 12:30:00Z]
  @ratings [:again, :hard, :good, :easy]

  defp exact_scheduler, do: Scheduler.new(enable_fuzzing: false)

  defp review_card(fields) do
    ExFsrs.new([card_id: 1, state: :review, step: nil, due: @now, last_review: @now] ++ fields)
  end

  describe "fuzz" do
    # py-fsrs's test_fuzzed_interval_stays_in_fuzz_range, plus 16, the interval
    # whose range moves if the 0.15 factor does.
    test "reaches every day of its range and none outside it" do
      :rand.seed(:exsss, {1, 2, 3})

      for {interval, range} <- [
            {3, 2..4},
            {10, 8..12},
            {16, 13..19},
            {30, 27..33},
            {100, 93..107}
          ] do
        drawn = for _ <- 1..2_000, uniq: true, do: Scheduler.get_fuzzed_interval(interval)

        assert Enum.sort(drawn) == Enum.to_list(range), "interval #{interval}"
      end
    end

    test "never schedules a review past maximum_interval" do
      :rand.seed(:exsss, {1, 2, 3})
      scheduler = Scheduler.new(maximum_interval: 100)
      card = review_card(stability: 1_000.0, difficulty: 5.0)

      for _ <- 1..200 do
        {reviewed, _log} = Scheduler.review_card(scheduler, card, :good, @now)
        assert DateTime.diff(reviewed.due, @now, :day) <= 100
      end
    end
  end

  describe "storage" do
    test "every state, step and rating survives to_map and from_map" do
      for state <- [:learning, :review, :relearning], step <- [nil, 0, 1], rating <- @ratings do
        card =
          review_card(stability: 3.5, difficulty: 6.25) |> Map.merge(%{state: state, step: step})

        log = ReviewLog.new(card, rating, @now, 1_200)

        assert card |> ExFsrs.to_map() |> ExFsrs.from_map() == card
        assert card |> Map.from_struct() |> ExFsrs.from_map() == card
        assert log |> ReviewLog.to_map() |> ReviewLog.from_map() == log
      end
    end
  end

  describe "the review log" do
    test "holds the card as it was before the review, with the time and duration given" do
      card = review_card(stability: 5.0, difficulty: 5.0)
      reviewed_at = DateTime.add(@now, 5, :day)
      expected = ReviewLog.new(card, :hard, reviewed_at, 1_200)

      assert {_card, ^expected} =
               Scheduler.review_card(exact_scheduler(), card, :hard, reviewed_at, 1_200)

      assert {_card, ^expected} = ExFsrs.review_card(card, :hard, reviewed_at, 1_200)
    end
  end

  describe "reschedule_card/3" do
    test "rebuilds from the logs alone, whatever state the card is in" do
      new = ExFsrs.new(card_id: 1, due: @now)
      studied = review_card(stability: 80.0, difficulty: 9.0)
      logs = for day <- [0, 3, 12], do: ReviewLog.new(new, :good, DateTime.add(@now, day, :day))

      assert Scheduler.reschedule_card(exact_scheduler(), studied, logs) ==
               Scheduler.reschedule_card(exact_scheduler(), new, logs)
    end

    test "with no logs gives a new card that keeps its id and due date" do
      studied = review_card(stability: 80.0, difficulty: 9.0)

      assert Scheduler.reschedule_card(exact_scheduler(), studied, []) ==
               ExFsrs.new(card_id: 1, due: @now)
    end
  end

  describe "stability limits" do
    # Golden from py-fsrs 6.3.4. After so long a gap the long-term formula
    # alone would give more than the 0.212 the card had.
    test "a lapse never raises stability" do
      card = review_card(stability: 0.212, difficulty: 6.4)
      reviewed_at = DateTime.add(@now, 730, :day)

      {lapsed, _log} = Scheduler.review_card(exact_scheduler(), card, :again, reviewed_at)

      assert_in_delta lapsed.stability, 0.20176633585888237, 1.0e-12
    end

    test "a same-day lapse stops at the 0.001 floor" do
      card = review_card(stability: 0.001, difficulty: 5.0)

      {lapsed, _log} = Scheduler.review_card(exact_scheduler(), card, :again, @now)

      assert lapsed.stability == 0.001
    end
  end
end
