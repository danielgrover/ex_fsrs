defmodule ExFsrs.Scheduler do
  @moduledoc """
  The FSRS scheduling algorithm: FSRS-6 by default, FSRS-7 on request.

  A scheduler holds the model weights and the scheduling policy built around
  them: the target retention, the learning and relearning steps, the interval
  cap, and whether intervals are fuzzed. It is a plain struct with no process
  behind it, so one scheduler can serve any number of cards concurrently.

      scheduler = ExFsrs.Scheduler.new(desired_retention: 0.85, enable_fuzzing: false)
      {card, log} = ExFsrs.Scheduler.review_card(scheduler, card, :good)

  Build schedulers with `new/1` rather than the struct literal: `decay` and
  `factor` are derived from `w[20]` there.

  ## How a review is scheduled

  Every review does two independent things:

    * **Memory state.** Stability and difficulty are recomputed from the rating
      and the time since the last review. A first review takes the initial
      values from the weights; a review within a day uses the short-term
      formula; a review a day or more later uses the long-term formula, which
      depends on the card's retrievability at the moment of review.

    * **Scheduling.** The card moves through the `:learning` → `:review` →
      `:relearning` state machine. Learning and relearning walk a list of steps
      measured in minutes; a card that graduates to `:review` gets an interval
      in days computed from its stability and the desired retention.

  Time units: steps are **minutes**, `next_interval/2` returns **days**, and
  `maximum_interval` is in **days**.

  ## FSRS-7

  The number of weights picks the model: 21 for FSRS-6, 34 for FSRS-7.

      ExFsrs.Scheduler.new(parameters: ExFsrs.FSRS7.default_parameters())

  The state machine, steps, interval cap and fuzz work the same way. Memory
  follows `ExFsrs.FSRS7` instead, which uses the exact time between reviews and
  keeps a second stability on the card, `stability_fast`. Intervals are still
  whole days and at least 1, so steps are what schedules anything sooner.

  A card belongs to the model that last reviewed it. Using it with the other one
  raises `ArgumentError`; `reschedule_card/3` moves it across by replaying its
  history.
  """

  alias ExFsrs.FSRS7

  @ratings [:again, :hard, :good, :easy]
  @rating_numbers %{again: 1, hard: 2, good: 3, easy: 4}

  # 1 minute, then 10 minutes.
  @learning_steps [1.0, 10.0]
  @relearning_steps [10.0]
  @maximum_interval 36_500
  @stability_min 0.001
  @parameter_count 21
  @fsrs7_parameter_count FSRS7.parameter_count()

  @default_parameters [
    # w[0..3]: initial stability after a first rating of Again, Hard, Good, Easy
    0.212,
    1.2931,
    2.3065,
    8.2956,
    # w[4]: initial difficulty base
    6.4133,
    # w[5]: initial difficulty scaling per rating
    0.8334,
    # w[6]: difficulty change per rating step away from Good
    3.0194,
    # w[7]: difficulty mean-reversion strength
    0.001,
    # w[8]: recall stability increase factor
    1.8722,
    # w[9]: recall stability decay exponent
    0.1666,
    # w[10]: recall retrievability sensitivity
    0.796,
    # w[11]: post-lapse stability base multiplier
    1.4835,
    # w[12]: post-lapse difficulty power (negative)
    0.0614,
    # w[13]: post-lapse previous-stability power
    0.2629,
    # w[14]: post-lapse retrievability sensitivity
    1.6483,
    # w[15]: hard penalty multiplier
    0.6014,
    # w[16]: easy bonus multiplier
    1.8729,
    # w[17]: short-term stability change rate
    0.5425,
    # w[18]: short-term rating offset
    0.0912,
    # w[19]: short-term last-stability decay exponent
    0.0658,
    # w[20]: forgetting-curve decay constant
    0.1542
  ]

  # Fuzz widens with the interval: each range adds `factor` per day of interval
  # that falls inside it. The last range is open-ended.
  @fuzz_ranges [
    %{start: 2.5, end: 7.0, factor: 0.15},
    %{start: 7.0, end: 20.0, factor: 0.1},
    %{start: 20.0, end: nil, factor: 0.05}
  ]

  @typedoc "A scheduler configuration. Build one with `new/1`."
  @type t :: %__MODULE__{
          parameters: [float()],
          desired_retention: float(),
          learning_steps: [number()],
          relearning_steps: [number()],
          maximum_interval: pos_integer(),
          enable_fuzzing: boolean(),
          model: :fsrs6 | :fsrs7,
          decay: float() | nil,
          factor: float() | nil
        }

  defstruct parameters: @default_parameters,
            desired_retention: 0.9,
            learning_steps: @learning_steps,
            relearning_steps: @relearning_steps,
            maximum_interval: @maximum_interval,
            enable_fuzzing: true,
            model: :fsrs6,
            decay: nil,
            factor: nil

  @doc """
  Builds a scheduler.

  ## Options

    * `:parameters` — 21 FSRS-6 weights, or 34 FSRS-7 weights to use that model
      instead. Defaults to the published FSRS-6 defaults, which are the result of
      optimizing across ~20,000 collections. `ExFsrs.Optimizer` fits personal
      FSRS-6 ones.
    * `:desired_retention` — the probability of recall to schedule for.
      Default `0.9`.
    * `:learning_steps` — minutes between reviews of a new card until it
      graduates. Default `[1.0, 10.0]`. An empty list graduates on the first
      review.
    * `:relearning_steps` — the same for a lapsed card. Default `[10.0]`.
    * `:maximum_interval` — cap on the interval in days. Default `36_500`.
    * `:enable_fuzzing` — randomize review-state intervals slightly so cards
      learned together do not stay due together. Default `true`.

  Raises `ArgumentError` unless exactly 21 or 34 parameters are given.
  """
  @spec new(keyword()) :: t()
  def new(opts \\ []) do
    parameters = Keyword.get(opts, :parameters, @default_parameters)

    model = model(length(List.wrap(parameters)))
    {decay, factor} = curve_constants(model, parameters)

    %__MODULE__{
      parameters: parameters,
      desired_retention: Keyword.get(opts, :desired_retention, 0.9),
      learning_steps: Keyword.get(opts, :learning_steps, @learning_steps),
      relearning_steps: Keyword.get(opts, :relearning_steps, @relearning_steps),
      maximum_interval: Keyword.get(opts, :maximum_interval, @maximum_interval),
      enable_fuzzing: Keyword.get(opts, :enable_fuzzing, true),
      model: model,
      decay: decay,
      factor: factor
    }
  end

  defp model(@parameter_count), do: :fsrs6
  defp model(@fsrs7_parameter_count), do: :fsrs7

  defp model(count) do
    raise ArgumentError,
          "expected #{@parameter_count} parameters, got #{count} " <>
            "(FSRS-7 takes #{@fsrs7_parameter_count})"
  end

  # FSRS-6 has one forgetting curve for every card. FSRS-7's depends on the card.
  defp curve_constants(:fsrs7, _parameters), do: {nil, nil}

  defp curve_constants(:fsrs6, parameters) do
    decay = -Enum.at(parameters, 20)
    {decay, :math.pow(0.9, 1 / decay) - 1}
  end

  @doc """
  Reviews a card, returning the updated card and a log of the review.

  `review_datetime` defaults to now; `review_duration` is an optional number of
  milliseconds recorded on the log and never used by the algorithm.

  The returned card has new stability, difficulty, state, step and due date.
  The log snapshots the card *as it was before* the review, so replaying logs
  through `reschedule_card/3` reconstructs the same history.
  """
  @spec review_card(t(), ExFsrs.t(), ExFsrs.rating(), DateTime.t(), non_neg_integer() | nil) ::
          {ExFsrs.t(), ExFsrs.ReviewLog.t()}
  def review_card(
        %__MODULE__{} = scheduler,
        %ExFsrs{} = card,
        rating,
        review_datetime \\ DateTime.utc_now(),
        review_duration \\ nil
      )
      when rating in @ratings do
    check_model!(card, scheduler)

    reviewed =
      card
      |> Map.merge(next_memory(card, rating, review_datetime, scheduler))
      |> Map.put(:last_review, review_datetime)

    {state, step, due} = next_schedule(reviewed, rating, review_datetime, scheduler)
    updated_card = %{reviewed | state: state, step: step, due: due}

    {updated_card, ExFsrs.ReviewLog.new(card, rating, review_datetime, review_duration)}
  end

  # Each model leaves its own numbers on a card, and read by the other they give a
  # plausible, wrong schedule rather than an error.
  #
  # Structs stored whole by an earlier version have neither `:stability_fast` nor
  # `:model`, and both mean FSRS-6. So does a 0.0 from a column's default.
  defp check_model!(card, scheduler) do
    fast = Map.get(card, :stability_fast)
    card_model = if is_number(fast) and fast > 0, do: :fsrs7, else: :fsrs6
    scheduler_model = Map.get(scheduler, :model, :fsrs6)

    if has_memory?(card) and card_model != scheduler_model do
      raise ArgumentError,
            "card #{card.card_id} was last reviewed with #{inspect(card_model)} and this " <>
              "scheduler uses #{inspect(scheduler_model)}. Replay the card's history with " <>
              "reschedule_card/3 to move it."
    end
  end

  # --- State machine ---------------------------------------------------------

  # Learning and relearning walk their step lists by identical rules; only the
  # state they stay in and the list they read differ. Review-state cards either
  # keep reviewing or lapse into relearning.
  # `card` already has its new memory; its state and step are still the old ones.
  defp next_schedule(%{state: :learning} = card, rating, datetime, scheduler) do
    step_through(scheduler.learning_steps, card, rating, datetime, scheduler)
  end

  defp next_schedule(%{state: :relearning} = card, rating, datetime, scheduler) do
    step_through(scheduler.relearning_steps, card, rating, datetime, scheduler)
  end

  defp next_schedule(%{state: :review}, :again, datetime, %{relearning_steps: [step | _]}) do
    {:relearning, 0, add_minutes(datetime, step)}
  end

  defp next_schedule(%{state: :review} = card, _rating, datetime, scheduler) do
    graduate(card, datetime, scheduler)
  end

  # No steps configured: every rating graduates straight to review.
  defp step_through([], card, _rating, datetime, scheduler) do
    graduate(card, datetime, scheduler)
  end

  defp step_through([first | _], card, :again, datetime, _scheduler) do
    {card.state, 0, add_minutes(datetime, first)}
  end

  defp step_through(steps, card, rating, datetime, scheduler) do
    # A card can sit at a step index the current scheduler no longer has —
    # restored from storage, or after the steps were shortened. py-fsrs
    # graduates it; a learning card with no step at all starts at 0.
    step = card.step || 0

    cond do
      step >= length(steps) or rating == :easy ->
        graduate(card, datetime, scheduler)

      rating == :hard ->
        {card.state, step, add_minutes(datetime, hard_interval(step, steps))}

      # :good
      step + 1 == length(steps) ->
        graduate(card, datetime, scheduler)

      true ->
        {card.state, step + 1, add_minutes(datetime, Enum.at(steps, step + 1))}
    end
  end

  # Hard at the first step repeats it with a longer wait: 1.5x a lone step, or
  # the midpoint of the first two. Later steps simply repeat.
  defp hard_interval(0, [only]), do: only * 1.5
  defp hard_interval(0, [first, second | _]), do: (first + second) / 2.0
  defp hard_interval(step, steps), do: Enum.at(steps, step)

  defp graduate(card, datetime, scheduler) do
    days = card |> next_interval(scheduler) |> maybe_fuzz(scheduler)
    {:review, nil, DateTime.add(datetime, days, :day)}
  end

  # Steps may be fractional minutes (e.g. 5.5); schedule to the second to keep
  # that precision, as py-fsrs does.
  defp add_minutes(datetime, minutes) do
    DateTime.add(datetime, round(minutes * 60), :second)
  end

  defp maybe_fuzz(days, %{enable_fuzzing: true, maximum_interval: max_ivl}) do
    get_fuzzed_interval(days, max_ivl)
  end

  defp maybe_fuzz(days, _scheduler), do: days

  # --- Memory state ----------------------------------------------------------

  # The card fields a review changes in the model's memory of the card.
  defp next_memory(card, rating, datetime, %{model: :fsrs7} = scheduler) do
    memory = if has_memory?(card), do: card

    FSRS7.next_memory(scheduler.parameters, memory, elapsed_days(card, datetime), rating)
  end

  defp next_memory(card, rating, datetime, scheduler) do
    if has_memory?(card) do
      %{
        stability: reviewed_stability(card, rating, datetime, scheduler),
        stability_fast: nil,
        difficulty: next_difficulty(card.difficulty, rating, scheduler)
      }
    else
      %{
        stability: initial_stability(rating, scheduler),
        stability_fast: nil,
        difficulty: initial_difficulty(rating, scheduler)
      }
    end
  end

  defp has_memory?(%{stability: s, difficulty: d}), do: s != nil and d != nil and s > 0

  defp reviewed_stability(card, rating, datetime, scheduler) do
    if days_since_last_review(card, datetime) < 1 do
      short_term_stability(card.stability, rating, scheduler)
    else
      retrievability = get_retrievability(card, datetime, scheduler)
      next_stability(card.difficulty, card.stability, retrievability, rating, scheduler)
    end
  end

  # FSRS-7 counts the time between reviews exactly, as fractional days.
  defp elapsed_days(%{last_review: nil}, _datetime), do: 0.0

  defp elapsed_days(%{last_review: last_review}, datetime) do
    DateTime.diff(datetime, last_review, :microsecond) / 86_400_000_000
  end

  defp days_since_last_review(%{last_review: nil}, _datetime), do: -1

  defp days_since_last_review(%{last_review: last_review}, datetime) do
    DateTime.diff(datetime, last_review, :day)
  end

  defp initial_stability(rating, scheduler) do
    max(w(scheduler, rating_number(rating) - 1), @stability_min)
  end

  defp initial_difficulty(rating, scheduler) do
    clamp_difficulty(initial_difficulty_unclamped(rating, scheduler))
  end

  defp initial_difficulty_unclamped(rating, scheduler) do
    w(scheduler, 4) - :math.exp(w(scheduler, 5) * (rating_number(rating) - 1)) + 1
  end

  # Difficulty moves against the rating (Again raises it, Easy lowers it), is
  # damped as it nears 10, and reverts slightly toward the Easy baseline.
  defp next_difficulty(difficulty, rating, scheduler) do
    delta = -(w(scheduler, 6) * (rating_number(rating) - 3))
    damped = difficulty + (10.0 - difficulty) * delta / 9.0
    baseline = initial_difficulty_unclamped(:easy, scheduler)
    w7 = w(scheduler, 7)

    clamp_difficulty(w7 * baseline + (1 - w7) * damped)
  end

  defp clamp_difficulty(difficulty), do: difficulty |> max(1.0) |> min(10.0)

  defp next_stability(difficulty, stability, retrievability, :again, scheduler) do
    max(next_forget_stability(difficulty, stability, retrievability, scheduler), @stability_min)
  end

  defp next_stability(difficulty, stability, retrievability, rating, scheduler) do
    max(
      next_recall_stability(difficulty, stability, retrievability, rating, scheduler),
      @stability_min
    )
  end

  # After a lapse, stability is the smaller of the long-term post-lapse formula
  # and the short-term Again result, so a lapse can never raise stability.
  defp next_forget_stability(difficulty, stability, retrievability, scheduler) do
    long_term =
      w(scheduler, 11) *
        :math.pow(difficulty, -w(scheduler, 12)) *
        (:math.pow(stability + 1, w(scheduler, 13)) - 1) *
        :math.exp((1 - retrievability) * w(scheduler, 14))

    short_term = stability / :math.exp(w(scheduler, 17) * w(scheduler, 18))

    min(long_term, short_term)
  end

  defp next_recall_stability(difficulty, stability, retrievability, rating, scheduler) do
    hard_penalty = if rating == :hard, do: w(scheduler, 15), else: 1.0
    easy_bonus = if rating == :easy, do: w(scheduler, 16), else: 1.0

    increase =
      :math.exp(w(scheduler, 8)) *
        (11 - difficulty) *
        :math.pow(stability, -w(scheduler, 9)) *
        (:math.exp((1 - retrievability) * w(scheduler, 10)) - 1) *
        hard_penalty *
        easy_bonus

    stability * (1 + increase)
  end

  # Same-day reviews do not follow the forgetting curve. A successful one never
  # shrinks stability; only Again can.
  defp short_term_stability(stability, rating, scheduler) do
    increase =
      :math.exp(w(scheduler, 17) * (rating_number(rating) - 3 + w(scheduler, 18))) *
        :math.pow(stability, -w(scheduler, 19))

    increase = if rating == :again, do: increase, else: max(increase, 1.0)

    max(stability * increase, @stability_min)
  end

  defp w(scheduler, index), do: Enum.at(scheduler.parameters, index)

  defp rating_number(rating), do: Map.fetch!(@rating_numbers, rating)

  # --- Intervals -------------------------------------------------------------

  @doc """
  The interval in whole days at which a card is expected to drop to the
  scheduler's desired retention.

  Takes a reviewed card or, for FSRS-6 only, its stability: under FSRS-7 the
  interval depends on the card's whole memory. At least 1 and at most
  `maximum_interval`.
  """
  @spec next_interval(ExFsrs.t() | float(), t()) :: pos_integer()
  def next_interval(card_or_stability, scheduler)

  def next_interval(%ExFsrs{} = card, %__MODULE__{model: :fsrs7} = scheduler) do
    check_model!(card, scheduler)

    scheduler.parameters
    |> FSRS7.next_interval(card, scheduler.desired_retention)
    |> whole_days(scheduler)
  end

  def next_interval(%ExFsrs{} = card, scheduler) do
    check_model!(card, scheduler)
    next_interval(card.stability, scheduler)
  end

  def next_interval(_stability, %__MODULE__{model: :fsrs7}) do
    raise ArgumentError, "an FSRS-7 interval needs the whole card, not only its stability"
  end

  def next_interval(stability, %__MODULE__{} = scheduler) do
    whole_days(
      stability / scheduler.factor *
        (:math.pow(scheduler.desired_retention, 1 / scheduler.decay) - 1),
      scheduler
    )
  end

  defp whole_days(days, scheduler) do
    days |> round() |> max(1) |> min(scheduler.maximum_interval)
  end

  @doc """
  Randomizes an interval (in days) with FSRS-6's cumulative-delta fuzz.

  Intervals under 2.5 days are returned unchanged. Longer ones are moved a
  few days either way, by more the longer they are, never below 2 days and
  never above `maximum_interval`.
  """
  @spec get_fuzzed_interval(number(), pos_integer()) :: pos_integer()
  def get_fuzzed_interval(interval_days, maximum_interval \\ @maximum_interval)

  def get_fuzzed_interval(interval_days, _maximum_interval) when interval_days < 2.5 do
    round(interval_days)
  end

  def get_fuzzed_interval(interval_days, maximum_interval) do
    delta = fuzz_delta(interval_days)
    max_ivl = min(round(interval_days + delta), maximum_interval)
    min_ivl = interval_days |> Kernel.-(delta) |> round() |> max(2) |> min(max_ivl)

    fuzzed = min_ivl + :rand.uniform(max_ivl - min_ivl + 1) - 1
    min(fuzzed, maximum_interval)
  end

  defp fuzz_delta(interval_days) do
    Enum.reduce(@fuzz_ranges, 1.0, fn range, delta ->
      delta + range.factor * days_within(interval_days, range.start, range.end)
    end)
  end

  defp days_within(interval_days, start, nil), do: max(interval_days - start, 0.0)

  defp days_within(interval_days, start, range_end) do
    max(min(interval_days, range_end) - start, 0.0)
  end

  @doc """
  The probability that the card is still remembered at `datetime`.

  Follows the FSRS-6 forgetting curve
  `(1 + factor × elapsed_days / stability) ^ decay`, where elapsed days are
  counted from the card's last review and floored at 0. Under FSRS-7 it is
  `ExFsrs.FSRS7.retrievability/3` at the exact time elapsed. A card that has
  never been reviewed, or has no stability, has retrievability `0.0`.
  """
  @spec get_retrievability(ExFsrs.t(), DateTime.t(), t()) :: float()
  def get_retrievability(card, datetime, scheduler)

  def get_retrievability(%ExFsrs{stability: s}, _datetime, _scheduler) when is_nil(s) or s <= 0,
    do: 0.0

  def get_retrievability(%ExFsrs{last_review: nil}, _datetime, _scheduler), do: 0.0

  def get_retrievability(%ExFsrs{} = card, datetime, %__MODULE__{model: :fsrs7} = scheduler) do
    check_model!(card, scheduler)
    FSRS7.retrievability(scheduler.parameters, card, elapsed_days(card, datetime))
  end

  def get_retrievability(%ExFsrs{} = card, datetime, %__MODULE__{} = scheduler) do
    check_model!(card, scheduler)
    elapsed_days = max(0, DateTime.diff(datetime, card.last_review, :day))
    :math.pow(1 + scheduler.factor * elapsed_days / card.stability, scheduler.decay)
  end

  # --- Rescheduling ----------------------------------------------------------

  @doc """
  Rebuilds a card by replaying its review history through this scheduler.

  Use it after changing parameters, retention, steps or model: the result is the card
  as it would be had this scheduler been in use all along. The replay honours
  `enable_fuzzing`, so disable it for a deterministic result.

  `review_logs` may be `ExFsrs.ReviewLog` structs or maps with `:rating`,
  `:review_datetime` and either `:card_id` or a `:card` carrying one. Order
  does not matter. Raises `ArgumentError` if any log belongs to another card.
  """
  @spec reschedule_card(t(), ExFsrs.t(), [ExFsrs.ReviewLog.t() | map()]) :: ExFsrs.t()
  def reschedule_card(%__MODULE__{} = scheduler, %ExFsrs{} = card, review_logs)
      when is_list(review_logs) do
    for log <- review_logs, log_card_id(log) != card.card_id do
      raise ArgumentError,
            "ReviewLog card_id #{log_card_id(log)} does not match Card card_id #{card.card_id}"
    end

    review_logs
    |> Enum.sort_by(&log_datetime/1, DateTime)
    |> Enum.reduce(ExFsrs.new(card_id: card.card_id, due: card.due), fn log, replayed ->
      {updated, _log} = review_card(scheduler, replayed, log_rating(log), log_datetime(log))
      updated
    end)
  end

  defp log_card_id(%{card: %{card_id: id}}), do: id
  defp log_card_id(%{card_id: id}), do: id

  defp log_rating(%{rating: rating}), do: rating
  defp log_datetime(%{review_datetime: datetime}), do: datetime
end
