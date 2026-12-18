"""Agents for Fishing Trip (MALIS, Project 2).

This file is a skeleton. Write all your agents in it.

Do NOT modify the class LearningAgent nor the function sail(): they define how
every learning agent interacts with the simulator, and they are used to run
your agents during grading.

Planning (Part II)
------------------
A planner reads the model of the bay (bay.states(), bay.model(), see trip.py)
and computes the best action for every state. It does not sail.

    planner = BestPlan()
    planner.solve(bay)
    value, cells = bay.evaluate(planner.act)
    bay.show(cells)

Learning (Parts III and IV)
---------------------------
A learning agent only sails. For every day, sail(agent, bay) calls:

    action = agent.choose(state)                      at the first hour
    agent.update(state, action, reward, next_state, next_action, done)
                                                      after every hour

next_action is the action the agent has already chosen for the next hour, with
choose(next_state). It is None at the end of the day.

When done is True, the day is over: next_state is the end of the day (hour 12,
or the wreck in the stormy bay). It has no future, so it has no value: do not
look it up in your tables (they only have hours 0 to 11). An agent only learns
through update(). It must not use bay.model() or bay.average_catch.

Example
-------
    from trip import FishingTrip
    from agents import RandomAgent, sail

    bay = FishingTrip(team=TEAM)
    agent = RandomAgent(seed=0)
    totals = sail(agent, bay, days=100)               # catch of each day
"""
import numpy as np

from trip import HOURS, N_ACTIONS, SIZE

# ---------------------------------------------------------------------------
# Provided: do not modify
# ---------------------------------------------------------------------------


class LearningAgent:
    """Base class for the agents of Parts III and IV.

    Parameters
    ----------
    gamma : float
        Discount factor (1.0: no discount).
    seed : int or None
        Seed of the agent's own random generator, self.rng. Use self.rng for
        any random decision, so that results can be reproduced.

    self.day counts the days already sailed (sail() increases it). Use it, for
    instance, to make the exploration change over the days.
    """

    def __init__(self, gamma=1.0, seed=None):
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.day = 0

    def choose(self, state):
        """Return the action for state (hour, x, y), an int between 0 and 4."""
        raise NotImplementedError

    def update(self, state, action, reward, next_state, next_action, done):
        """Called after every hour with what happened."""

    def greedy(self, state):
        """Best action for state according to what the agent learned, without
        exploration. Used to draw the learned route with bay.evaluate(agent.greedy)."""
        raise NotImplementedError


def sail(agent, bay, days):
    """Sail days days of bay with agent, which keeps learning from one day to the next.

    Returns a numpy array with the catch of each day (kg).
    """
    totals = np.zeros(days)
    for d in range(days):
        state = bay.reset()
        action = int(agent.choose(state))
        done = False
        while not done:
            next_state, reward, done = bay.step(action)
            next_action = None if done else int(agent.choose(next_state))
            agent.update(state, action, reward, next_state, next_action, done)
            state, action = next_state, next_action
        totals[d] = bay.total
        agent.day += 1
    return totals


# ---------------------------------------------------------------------------
# Provided example agent (baseline)
# ---------------------------------------------------------------------------


class RandomAgent(LearningAgent):
    """Chooses an action uniformly at random every hour. Learns nothing."""

    def choose(self, state):
        return int(self.rng.integers(N_ACTIONS))

    def greedy(self, state):
        return 4


# ---------------------------------------------------------------------------
# Your planner (Part II)
# ---------------------------------------------------------------------------


class BestPlan:
    """Task 5: the best plan, computed backwards from the last hour of the day.

    solve(bay) fills self.value and self.policy, two numpy arrays of shape
    (HOURS, SIZE, SIZE): for every state (hour, x, y), the best expected catch
    from that state to the end of the day, and the action that achieves it.

    bay.model(state, action) returns (next_state, reward, done). When done is
    True, the day is over after this action: nothing more can be caught, and
    next_state (hour 12) is not in the arrays.
    """

    def __init__(self):
        self.value = np.zeros((HOURS, SIZE, SIZE))
        self.policy = np.zeros((HOURS, SIZE, SIZE), dtype=int)

    def solve(self, bay):
        for t in range(HOURS - 1, -1, -1):              # from 17:00 back to 6:00
            for x in range(SIZE):
                for y in range(SIZE):
                    best_value, best_action = -np.inf, 0
                    for a in range(N_ACTIONS):          # try all 5 actions
                        (nt, nx, ny), reward, done = bay.model((t, x, y), a)
                        if done:                        # last hour: no future
                            v = reward
                        else:                           # catch now + best value one hour later
                            v = reward + self.value[nt, nx, ny]
                        if v > best_value:
                            best_value, best_action = v, a
                    self.value[t, x, y] = best_value
                    self.policy[t, x, y] = best_action

    def act(self, state):
        """Best action for state (hour, x, y)."""
        t, x, y = state
        return int(self.policy[t, x, y])


# ---------------------------------------------------------------------------
# Your learning agents (Parts III and IV)
# ---------------------------------------------------------------------------


class QLearningAgent(LearningAgent):
    """Task 8: Q-learning (off-policy), with epsilon-greedy exploration.

    Memory: a table Q[hour, x, y, action], the estimated catch from that state
    until night if the action is taken now.

    Choice: with probability epsilon a random action, otherwise an action with
    the highest Q (ties broken at random).

    Parameters
    ----------
    alpha : float
        Step size of each update.
    epsilon : float
        Exploration probability (its value on the first day if it decreases).
    initial_value : float
        Starting value of every Q (50 kg is optimistic).
    gamma : float
        Discount factor (1.0: no discount).
    seed : int or None
        Seed of the agent's random generator.
    epsilon_decay : float or None
        None: epsilon stays fixed. Otherwise, on day d the exploration
        probability is epsilon / (1 + d / epsilon_decay) (Task 12).

    Note: greedy() uses np.argmax, which returns the first of several equal
    values (action 0 for a state that was never updated).

    Note: without discount (gamma = 1), Q(state, action) estimates the catch
    from that state until night, not the catch of a single hour.
    """

    def __init__(self, alpha=0.1, epsilon=0.1,
                 initial_value=50.0, gamma=1.0,
                 seed=None, epsilon_decay=None):

        super().__init__(gamma=gamma, seed=seed)

        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay

        self.Q = np.full(
            (HOURS, SIZE, SIZE, N_ACTIONS),
            initial_value,
            dtype=float
        )

    def current_epsilon(self):
        """Exploration probability of the current day."""
        if self.epsilon_decay is None:
            return self.epsilon
        return self.epsilon / (1 + self.day / self.epsilon_decay)

    def choose(self, state):

        # Exploration
        if self.rng.random() < self.current_epsilon():
            return int(self.rng.integers(N_ACTIONS))

        # Exploitation with random tie-breaking
        values = self.Q[state]
        best_actions = np.flatnonzero(
            values == values.max()
        )

        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward,
               next_state, next_action, done):

        t, x, y = state

        old_q = self.Q[t, x, y, action]

        # Calculate the TD target
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(
                self.Q[next_state]
            )

        # Q-learning update
        self.Q[t, x, y, action] = (
            old_q + self.alpha * (target - old_q)
        )

    def greedy(self, state):

        return int(np.argmax(self.Q[state]))


# Tasks 11 and 12 (optional): add your SARSA agent below, as a subclass of LearningAgent
# (or of your QLearningAgent, if you want to reuse its code).


class SarsaAgent(QLearningAgent):
    """Tasks 11 and 12: SARSA (on-policy).

    Same table, exploration and parameters as QLearningAgent. Only the target
    of the update differs: it uses Q(next_state, next_action), the action the
    boat will really take next (possibly an exploratory one), instead of the
    best action of next_state. The learned values therefore include the risk
    of exploring, for instance next to rocks.
    """

    def __init__(self, alpha=0.1, epsilon=0.1,
                 initial_value=50.0, gamma=1.0,
                 seed=None, epsilon_decay=None):
        super().__init__(gamma=gamma, seed=seed)
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.Q = np.full((HOURS, SIZE, SIZE, N_ACTIONS), initial_value, dtype=float)

    def current_epsilon(self):
        if self.epsilon_decay is None:
            return self.epsilon
        return self.epsilon / (1 + self.day / self.epsilon_decay)

    def choose(self, state):
        if self.rng.random() < self.current_epsilon():
            return int(self.rng.integers(N_ACTIONS))
        values = self.Q[state]
        best_actions = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, next_action, done):
        t, x, y = state
        old_q = self.Q[t, x, y, action]
        target = reward if done else reward + self.gamma * np.max(self.Q[next_state])
        self.Q[t, x, y, action] = old_q + self.alpha * (target - old_q)

    def greedy(self, state):
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward,
               next_state, next_action, done):

        target = reward
        if not done:    # the end of the day has no value
            target += self.gamma * self.Q[(*next_state, next_action)]

        self.Q[(*state, action)] += self.alpha * (target - self.Q[(*state, action)])
