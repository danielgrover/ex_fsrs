defmodule ExFsrs.FSRS7Test do
  @moduledoc """
  Pins FSRS-7 to its reference implementations.

  The golden values come from running `ts-fsrs` 6's `algorithm.ts` with its
  8-decimal rounding switched off. The histories are the ones `ts-fsrs` publishes
  from `fsrs-rs`, computed there in 32-bit floats, hence their looser tolerance.
  """
  use ExUnit.Case, async: true

  alias ExFsrs.FSRS7
  alias ExFsrs.ReviewLog
  alias ExFsrs.Scheduler

  @w FSRS7.default_parameters()
  @now ~U[2026-01-01 12:00:00Z]

  # {elapsed days, rating, recall before, slow stability, fast stability,
  #  difficulty, interval at 90%, interval at 80%}
  @golden [
    {0, :easy, nil, 11.7841, 9.427280000000001, 1.0, 53.86951316227522, 331.67129186479383},
    {0.001, :hard, 0.9973597140402229, 12.2294744573799, 13.95128349789573, 4.636193001738953,
     19.36770474662838, 126.06384148103697},
    {0.25, :again, 0.9745675743486879, 2.6588408766063245, 0.34851673214253737, 9.259369376354641,
     0.013971342801108613, 1.7849898551547254},
    {0, :good, 0.9999899999999999, 2.6589442342799865, 0.34851673214253737, 9.169075684330048,
     0.015243312263753153, 1.86664227194783},
    {1.5, :easy, 0.8094866753511597, 5.028668965467888, 25.82618086269955, 8.743262785070199,
     1.1840805370958696, 10.460883078122556},
    {2.75, :hard, 0.8682053302735445, 7.37282207762925, 65.00049347477555, 9.166954152327582,
     2.297324618984, 17.156753096137482},
    {100.5, :again, 0.6977027568125661, 2.316326726946999, 0.8947854498318433, 9.615684744976862,
     0.014903949856951067, 1.2454120716190684}
  ]

  # Weights the defaults leave at zero or at a value that hides a term: w[29], and
  # w[7], w[24] and w[33] alongside it.
  @custom @w
          |> List.replace_at(7, 2.4)
          |> List.replace_at(24, 0.2)
          |> List.replace_at(29, 0.4)
          |> List.replace_at(33, 0.1)

  @custom_golden [
    {0, :hard, nil, 2.2395, 1.7916, 5.261278312731786, 1.2137067460878719, 7.278037354482046},
    {0.4, :good, 0.9233901646680284, 5.771459742335325, 83.59098455717105, 5.210965531343422,
     10.728827984879919, 33.27517212893448},
    {6.5, :easy, 0.9298941653127253, 14.135676370792542, 418.8105577773589, 3.2221859692026737,
     45.52729507278353, 136.23611384946366},
    {40, :again, 0.9090679098274567, 3.104039140639204, 1.3034657046307976, 8.730394105866088,
     0.2275196399175377, 3.257139892937828},
    {0.01, :good, 0.9333164242908267, 4.77756401895067, 13.623087240554426, 8.645390166546381,
     2.883846353552752, 10.357656611547316}
  ]

  # {elapsed days, rating, slow stability, fast stability, difficulty}
  @fsrs_rs_histories [
    [
      {0, :again, 0.1104, 0.08832, 6.1686},
      {0, :good, 0.11041191, 0.08832, 6.109214},
      {1, :good, 0.91686124, 44.444206, 6.0504217},
      {3, :good, 3.5337858, 193.5973, 5.9922175},
      {8, :good, 10.186002, 407.62646, 5.934595},
      {21, :good, 25.985723, 700.5589, 5.877549}
    ],
    [
      {0, :again, 0.1104, 0.08832, 6.1686},
      {0.99791664, :again, 0.06706447, 0.016565936, 8.047908},
      {0.82361114, :again, 0.04536918, 0.0034119464, 8.764432},
      {1.0388889, :again, 0.0329967, 0.00074974925, 9.098293},
      {0.0013888889, :good, 0.14780034, 2.8802187, 9.009611},
      {0.0020833334, :good, 0.24254547, 7.019944, 8.921815},
      {0.0020833334, :good, 0.3307042, 10.166433, 8.834897},
      {0.0027777778, :good, 0.4365655, 13.619719, 8.748848}
    ]
  ]

  defp scheduler(opts \\ []) do
    Scheduler.new([parameters: @w, enable_fuzzing: false] ++ opts)
  end

  defp assert_close(actual, expected, tolerance) do
    assert_in_delta actual, expected, abs(expected) * tolerance
  end

  defp assert_memory(memory, {slow, fast, difficulty}, tolerance) do
    assert_close(memory.stability, slow, tolerance)
    assert_close(memory.stability_fast, fast, tolerance)
    assert_close(memory.difficulty, difficulty, tolerance)
  end

  describe "the model" do
    test "matches ts-fsrs on memory, recall and intervals" do
      for {w, golden} <- [{@w, @golden}, {@custom, @custom_golden}] do
        Enum.reduce(golden, nil, fn {days, rating, recall, slow, fast, difficulty, at_90, at_80},
                                    memory ->
          if memory, do: assert_close(FSRS7.retrievability(w, memory, days), recall, 1.0e-12)

          next = FSRS7.next_memory(w, memory, days, rating)

          assert_memory(next, {slow, fast, difficulty}, 1.0e-12)
          assert_close(FSRS7.next_interval(w, next, 0.9), at_90, 1.0e-11)
          assert_close(FSRS7.next_interval(w, next, 0.8), at_80, 1.0e-11)
          next
        end)
      end
    end

    # Limits and golden values from ts-fsrs.
    test "keeps memory, decay and retention within the model's limits" do
      longest = %{stability: 36_000.0, stability_fast: 36_000.0, difficulty: 2.0}
      shortest = %{stability: 0.0001, stability_fast: 0.0001, difficulty: 9.0}

      assert %{stability: 36_500.0, stability_fast: 36_500.0, difficulty: 1.0} =
               FSRS7.next_memory(@w, longest, 36_500, :easy)

      assert %{stability: 0.0001, stability_fast: 0.0001} =
               FSRS7.next_memory(@w, shortest, 30, :again)

      memory = %{stability: 10.0, stability_fast: 8.0, difficulty: 5.0}

      for {decay, recall} <- [{0.001, 0.902191296558968}, {3.0, 0.8628333786389834}] do
        w = List.replace_at(@w, 24, decay)
        assert_close(FSRS7.retrievability(w, memory, 20), recall, 1.0e-12)
      end

      assert FSRS7.next_interval(@w, memory, 0.9999) == 0.0
    end

    test "matches the histories published from fsrs-rs" do
      for history <- @fsrs_rs_histories do
        Enum.reduce(history, nil, fn {days, rating, slow, fast, difficulty}, memory ->
          next = FSRS7.next_memory(@w, memory, days, rating)
          assert_memory(next, {slow, fast, difficulty}, 1.0e-4)
          next
        end)
      end
    end

    # Golden from ts-fsrs. No published history reaches either limit, and only a
    # raised w[10] reaches the second.
    test "a lapse caps the fast stability by the slow one, and never raises either" do
      memory = %{stability: 0.02, stability_fast: 900.0, difficulty: 5.0}

      lapsed = FSRS7.next_memory(@w, memory, 400, :again)
      assert_close(lapsed.stability, 0.014390560886322613, 1.0e-12)
      assert_close(lapsed.stability_fast, 0.011512448709058092, 1.0e-12)

      lapsed = @w |> List.replace_at(10, 1.4) |> FSRS7.next_memory(memory, 400, :again)
      assert lapsed.stability == 0.02
      assert_close(lapsed.stability_fast, 0.016, 1.0e-12)
    end

    test "an interval ends where recall reaches the target, at any stability" do
      for slow <- [0.0001, 0.1, 10.0, 5_000.0],
          fast <- [0.0001, 1.0, 900.0],
          target <- [0.7, 0.9] do
        memory = %{stability: slow, stability_fast: fast, difficulty: 6.0}
        days = FSRS7.next_interval(@w, memory, target)

        # At the model's 36,500-day limit, recall is still above the target.
        if days < 36_499 do
          assert_in_delta FSRS7.retrievability(@w, memory, days), target, 1.0e-3
        else
          assert FSRS7.retrievability(@w, memory, days) >= target
        end
      end
    end

    test "a review dated before the last one counts as no time passed" do
      memory = FSRS7.next_memory(@w, nil, 0, :good)

      assert FSRS7.retrievability(@w, memory, -3) == FSRS7.retrievability(@w, memory, 0)
      assert FSRS7.next_memory(@w, memory, -3, :good) == FSRS7.next_memory(@w, memory, 0, :good)
    end
  end

  describe "a scheduler with 34 weights" do
    test "uses the exact time between reviews" do
      {first, _log} = Scheduler.review_card(scheduler(), ExFsrs.new(due: @now), :good, @now)
      later = DateTime.add(@now, 23, :hour)
      {second, log} = Scheduler.review_card(scheduler(), first, :good, later)

      expected = FSRS7.next_memory(@w, first, 23 / 24, :good)

      assert Map.take(second, [:stability, :stability_fast, :difficulty]) == expected
      assert log.card == first

      assert Scheduler.get_retrievability(first, later, scheduler()) ==
               FSRS7.retrievability(@w, first, 23 / 24)
    end

    test "counts minutes, not only hours and days" do
      {first, _log} = Scheduler.review_card(scheduler(), ExFsrs.new(due: @now), :good, @now)
      {second, _log} = Scheduler.review_card(scheduler(), first, :good, first.due)

      assert DateTime.diff(first.due, @now) == 600
      assert second.stability == FSRS7.next_memory(@w, first, 10 / 1440, :good).stability
      assert second.stability > first.stability
    end

    test "honours the desired retention, and fuzz" do
      card = ExFsrs.new(due: @now)

      # 13 days at 95%, 332 at 80%.
      days =
        for retention <- [0.95, 0.8] do
          scheduler = scheduler(desired_retention: retention)
          {reviewed, _log} = Scheduler.review_card(scheduler, card, :easy, @now)
          DateTime.diff(reviewed.due, @now, :day)
        end

      assert days == [13, 332]

      :rand.seed(:exsss, {1, 2, 3})
      fuzzy = Scheduler.new(parameters: @w)

      drawn =
        for _ <- 1..200, uniq: true do
          {reviewed, _log} = Scheduler.review_card(fuzzy, card, :easy, @now)
          DateTime.diff(reviewed.due, @now, :day)
        end

      assert Enum.count_until(drawn, 2) == 2
      assert Enum.all?(drawn, &(&1 in 49..59))
    end

    test "walks the same steps as FSRS-6, then schedules whole days" do
      card = ExFsrs.new(due: @now)
      {step, _log} = Scheduler.review_card(scheduler(), card, :good, @now)
      assert {step.state, step.step, DateTime.diff(step.due, @now)} == {:learning, 1, 600}

      # 53.9 days.
      {easy, _log} = Scheduler.review_card(scheduler(), card, :easy, @now)
      assert {easy.state, easy.step, DateTime.diff(easy.due, @now)} == {:review, nil, 54 * 86_400}
      assert Scheduler.next_interval(easy, scheduler()) == 54
      assert Scheduler.next_interval(easy, scheduler(maximum_interval: 30)) == 30

      # Three seconds: with no steps it still waits a day.
      {again, _log} = Scheduler.review_card(scheduler(learning_steps: []), card, :again, @now)
      assert {again.state, DateTime.diff(again.due, @now)} == {:review, 86_400}
    end

    test "the second stability survives storage" do
      {card, _log} = Scheduler.review_card(scheduler(), ExFsrs.new(due: @now), :good, @now)

      assert card.stability_fast > 0
      assert card |> ExFsrs.to_map() |> ExFsrs.from_map() == card
    end
  end

  describe "using both models" do
    test "21 weights, or none, is still FSRS-6" do
      assert Scheduler.new().model == :fsrs6

      {card, _log} = ExFsrs.review_card(ExFsrs.new(due: @now), :good, @now)
      assert card.stability == 2.3065
      assert card.stability_fast == nil

      # Stored before the second stability existed.
      stored = card |> ExFsrs.to_map() |> Map.delete("stability_fast")
      assert ExFsrs.from_map(stored) == card
    end

    test "a card from one model is refused by the other" do
      new = ExFsrs.new(due: @now)
      fsrs6 = Scheduler.new(enable_fuzzing: false)
      {old_card, _log} = Scheduler.review_card(fsrs6, new, :good, @now)
      {new_card, _log} = Scheduler.review_card(scheduler(), new, :good, @now)

      for {card, wrong} <- [{old_card, scheduler()}, {new_card, fsrs6}],
          use <- [
            &Scheduler.review_card(wrong, &1, :good, @now),
            &Scheduler.get_retrievability(&1, @now, wrong),
            &Scheduler.next_interval(&1, wrong)
          ] do
        assert_raise ArgumentError, ~r/reschedule_card/, fn -> use.(card) end
      end

      assert_raise ArgumentError, ~r/whole card/, fn ->
        Scheduler.next_interval(10.0, scheduler())
      end
    end

    test "zeroes for a card never reviewed are not another model's memory" do
      card = ExFsrs.new(due: @now, stability: 0.0, difficulty: 0.0)

      {reviewed, _log} = Scheduler.review_card(scheduler(), card, :good, @now)
      assert reviewed.stability == Enum.at(@w, 2)
    end

    test "a second stability of zero, from a column's default, is still FSRS-6" do
      fsrs6 = Scheduler.new(enable_fuzzing: false)

      for {stability, difficulty} <- [{0.0, 0.0}, {20.0, 5.0}], rating <- [:good, :easy] do
        fields = [due: @now, last_review: @now, stability: stability, difficulty: difficulty]
        stored = ExFsrs.new(fields ++ [card_id: 1, stability_fast: 0.0])
        later = DateTime.add(@now, 5, :day)

        {reviewed, _log} = Scheduler.review_card(fsrs6, stored, rating, later)

        assert {^reviewed, _log} =
                 Scheduler.review_card(fsrs6, %{stored | stability_fast: nil}, rating, later)

        assert {_card, _log} = Scheduler.review_card(fsrs6, reviewed, :good, later)
      end

      reviewed = ExFsrs.new(stability: 20.0, difficulty: 5.0, stability_fast: 0.0)

      assert_raise ArgumentError, ~r/reschedule_card/, fn ->
        Scheduler.review_card(scheduler(), reviewed, :good, @now)
      end
    end

    test "structs saved whole before FSRS-7 existed still work" do
      fsrs6 = Scheduler.new(enable_fuzzing: false)
      {card, _log} = Scheduler.review_card(fsrs6, ExFsrs.new(due: @now), :easy, @now)
      later = DateTime.add(@now, 8, :day)

      # As read back from `:erlang.term_to_binary/1`, ETS or DETS.
      stored =
        :erlang.term_to_binary({Map.delete(card, :stability_fast), Map.delete(fsrs6, :model)})

      {old_card, old_scheduler} = :erlang.binary_to_term(stored)

      assert {reviewed, old_log} = Scheduler.review_card(old_scheduler, old_card, :good, later)
      assert {^reviewed, log} = Scheduler.review_card(fsrs6, card, :good, later)

      assert ExFsrs.to_map(old_card) == ExFsrs.to_map(card)
      assert ReviewLog.to_map(old_log) == ReviewLog.to_map(log)

      assert Scheduler.get_retrievability(old_card, later, old_scheduler) ==
               Scheduler.get_retrievability(card, later, fsrs6)
    end

    test "a card never reviewed has no interval or recall to ask for" do
      new = ExFsrs.new(due: @now)

      for ask <- [
            fn -> Scheduler.next_interval(new, scheduler()) end,
            fn -> FSRS7.next_interval(@w, new, 0.9) end,
            fn -> FSRS7.retrievability(@w, new, 5) end,
            fn -> FSRS7.next_memory(@w, new, 0, :good) end
          ] do
        assert_raise ArgumentError, ~r/not the memory of a card reviewed/, ask
      end
    end

    test "replaying its history moves a card across, and back" do
      new = ExFsrs.new(card_id: 1, due: @now)
      fsrs6 = Scheduler.new(enable_fuzzing: false)
      logs = for day <- [0, 2, 9], do: ReviewLog.new(new, :good, DateTime.add(@now, day, :day))

      old_card = Scheduler.reschedule_card(fsrs6, new, logs)
      moved = Scheduler.reschedule_card(scheduler(), old_card, logs)

      assert moved == Scheduler.reschedule_card(scheduler(), new, logs)
      assert Scheduler.reschedule_card(fsrs6, moved, logs) == old_card
    end

    test "any other number of weights is an error" do
      for count <- [0, 19, 35] do
        assert_raise ArgumentError,
                     ~r/expected 21 parameters, got #{count} .FSRS-7 takes 34/,
                     fn ->
                       Scheduler.new(parameters: List.duplicate(0.5, count))
                     end
      end
    end
  end
end
