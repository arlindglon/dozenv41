// =============================================================================
// ExclusionLearner — Smart Number Exclusion Learning System v2.0
// =============================================================================
// This module learns from past exclusion MISTAKES to prevent them in the future.
//
// Core Insight: When an excluded number hits, it's a FAILURE. We need to:
// 1. Remember which numbers we wrongly excluded
// 2. Learn the CONTEXT in which we excluded them (what was the pattern?)
// 3. Never make the same mistake again in a similar context
// 4. Build a "do-not-exclude" blacklist that grows smarter over time
//
// Architecture:
// - Per-number danger tracking: each number has a "danger score" (how risky to exclude)
// - Context-aware blacklist: same number may be safe to exclude in one context, dangerous in another
// - Wheel neighbor learning: when a number hits after being excluded, its wheel neighbors get protected too
// - Progressive protection: numbers that hit after exclusion get increasing protection
// - Exclusion audit: after each spin, check how close excluded numbers came to hitting
// =============================================================================

import { getDozen } from './types';

// =============================================================================
// Types
// =============================================================================

export interface NumberDangerProfile {
  /** The roulette number */
  number: number;
  /** How many times this number was excluded and then HIT (danger!) */
  excludedHitCount: number;
  /** How many times this number was excluded and didn't hit (safe) */
  excludedSafeCount: number;
  /** Danger score: 0.0 = perfectly safe to exclude, 1.0 = NEVER exclude */
  dangerScore: number;
  /** Last time this number was excluded and hit (spin index) */
  lastDangerousExclusion: number;
  /** EMA of danger score (smoothed) */
  emaDanger: number;
  /** Wheel neighbors that are also protected when this number is protected */
  wheelNeighbors: number[];
}

export interface ExclusionContext {
  /** The dozens predicted for this bet */
  predictedDozens: number[];
  /** The last 3 numbers that appeared */
  lastNumbers: number[];
  /** Gap for each dozen */
  dozenGaps: Record<number, number>;
  /** Current entropy level */
  entropyLevel: 'low' | 'medium' | 'high';
  /** Consecutive miss count */
  consecutiveMisses: number;
  /** Confidence of the prediction */
  confidence: number;
}

export interface ExclusionRule {
  /** Context pattern that triggers this rule */
  contextPattern: string;
  /** Numbers to NEVER exclude in this context */
  protectedNumbers: number[];
  /** How many times this rule has been activated */
  activations: number;
  /** How many times activation prevented a wrong exclusion */
  saves: number;
  /** Confidence in this rule (0.0 - 1.0) */
  confidence: number;
  /** When this rule was created */
  createdAt: number;
}

export interface ExclusionLearnerState {
  numberProfiles: Record<number, NumberDangerProfile>;
  exclusionRules: ExclusionRule[];
  totalExclusions: number;
  totalHits: number;
  totalSaves: number;
  recentHitRate: number;
}

// =============================================================================
// Roulette Wheel Physical Order
// =============================================================================

/** Physical order of numbers on a European roulette wheel */
const WHEEL_ORDER = [
  0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36,
  11, 30, 8, 23, 10, 5, 24, 16, 33, 1, 20, 14, 31, 9,
  22, 18, 29, 7, 28, 12, 35, 3, 26
];

/** Map from number to its index on the wheel */
const WHEEL_INDEX = new Map<number, number>();
WHEEL_ORDER.forEach((n, i) => WHEEL_INDEX.set(n, i));

/** Get wheel neighbors of a number (how many positions to each side) */
function getWheelNeighbors(num: number, spread: number = 2): number[] {
  const idx = WHEEL_INDEX.get(num);
  if (idx === undefined) return [];
  const neighbors: number[] = [];
  for (let offset = -spread; offset <= spread; offset++) {
    if (offset === 0) continue;
    const neighborIdx = (idx + offset + WHEEL_ORDER.length) % WHEEL_ORDER.length;
    neighbors.push(WHEEL_ORDER[neighborIdx]);
  }
  return neighbors;
}

/** Get all numbers in a dozen */
function getDozenNumbers(dozen: number): number[] {
  if (dozen === 1) return [1,2,3,4,5,6,7,8,9,10,11,12];
  if (dozen === 2) return [13,14,15,16,17,18,19,20,21,22,23,24];
  if (dozen === 3) return [25,26,27,28,29,30,31,32,33,34,35,36];
  return [];
}

// =============================================================================
// ExclusionLearner Class
// =============================================================================

export class ExclusionLearner {
  // ---- Per-number danger profiles ----
  private numberProfiles: Map<number, NumberDangerProfile> = new Map();

  // ---- Context-aware exclusion rules ----
  private exclusionRules: ExclusionRule[] = [];

  // ---- Global tracking ----
  private totalExclusions: number = 0;
  private totalHits: number = 0;
  private totalSaves: number = 0;
  private spinCount: number = 0;

  // ---- Recent exclusion hit rate tracking ----
  private recentExclusionResults: boolean[] = []; // true = excluded number hit (BAD)
  private readonly maxRecentResults = 50;

  // ---- Number-level Markov tracking (which number follows which) ----
  private numberTransitions: Map<number, Map<number, number>> = new Map(); // prevNum → (nextNum → count)
  private numberTransitionTotal: Map<number, number> = new Map(); // prevNum → total transitions

  // ---- "Hot number" tracking (numbers that appear frequently) ----
  private recentNumberFreq: Map<number, number> = new Map();
  private readonly freqWindow = 20;

  // ---- Protection decay rate ----
  private readonly dangerDecayRate = 0.95; // Danger decays by 5% per 10 spins
  private readonly dangerBoostOnHit = 0.45; // Boost danger by 45% when excluded number hits (increased from 35%)
  private readonly dangerReduceOnSafe = 0.05; // Reduce danger by 5% when safely excluded
  private readonly neighborProtectSpread = 3; // Protect this many wheel neighbors
  private readonly neighborProtectFraction = 0.25; // Fraction of danger score to propagate to neighbors (increased from 0.15)

  // ---- External danger scores from Supabase (cross-session learning) ----
  // These are persisted by the xgboost-service in the xgb_state table under
  // key 'exclusion_learning_v1'. They track how often each number hit when
  // excluded across ALL sessions. We blend them with our in-memory learning
  // so the system remembers dangerous-to-exclude numbers even after a restart.
  private externalDangerBoost: Map<number, number> = new Map();

  // ---- Adaptive exclusion count parameters ----
  // ALWAYS exclude exactly 6 numbers — user requirement
  private readonly minExclusions = 6; // Never exclude fewer than this
  private readonly maxExclusions = 6; // Never exclude more than this
  private readonly defaultExclusions = 6; // Default exclusion count

  constructor() {
    // Initialize profiles for all 37 numbers
    for (let n = 0; n <= 36; n++) {
      this.numberProfiles.set(n, {
        number: n,
        excludedHitCount: 0,
        excludedSafeCount: 0,
        dangerScore: 0.0,
        lastDangerousExclusion: -1,
        emaDanger: 0.0,
        wheelNeighbors: getWheelNeighbors(n, this.neighborProtectSpread),
      });
    }
  }

  // ===========================================================================
  // External danger scores from Supabase (cross-session persistence)
  // ===========================================================================

  /**
   * Set external danger scores fetched from the xgboost-service's
   * `/api/exclusion-learning` endpoint. These scores are persisted in Supabase
   * and track how often each number hit when excluded across ALL sessions.
   *
   * We blend them into our in-memory `scoreNumberDanger` so the system
   * remembers dangerous-to-exclude numbers even after a full restart.
   *
   * @param scores - Map from number (0-36) to danger score (0.0 - 1.0)
   */
  setExternalDangerBoost(scores: Map<number, number>): void {
    this.externalDangerBoost = new Map(scores);
  }

  /** Get a copy of the current external danger boost map (for diagnostics) */
  getExternalDangerBoost(): Map<number, number> {
    return new Map(this.externalDangerBoost);
  }

  // ===========================================================================
  // MAIN API: recordExclusionResult — called after every spin
  // ===========================================================================

  /**
   * Record the outcome of an exclusion. If an excluded number hit, learn from it.
   * If all excluded numbers were safe, also learn from that.
   *
   * @param excludedNumbers - The numbers that were excluded from the bet
   * @param actualNumber - The number that actually hit
   * @param context - The context in which the exclusion was made
   */
  recordExclusionResult(
    excludedNumbers: number[],
    actualNumber: number,
    context: ExclusionContext
  ): void {
    this.spinCount++;
    this.totalExclusions++;

    // Update number-level Markov transitions
    this.updateNumberMarkov(context.lastNumbers, actualNumber);

    // Update recent number frequency
    this.updateRecentFrequency(actualNumber);

    // Check if any excluded number hit
    const hitExcluded = excludedNumbers.includes(actualNumber);

    if (hitExcluded) {
      this.totalHits++;
      this.recentExclusionResults.push(true);

      // CRITICAL: An excluded number hit! This is a MISTAKE. Learn from it.
      this.learnFromExclusionHit(actualNumber, excludedNumbers, context);
    } else {
      this.recentExclusionResults.push(false);

      // Good: excluded numbers were all safe. Mildly reduce their danger.
      this.learnFromSafeExclusion(excludedNumbers, actualNumber);
    }

    if (this.recentExclusionResults.length > this.maxRecentResults) {
      this.recentExclusionResults.shift();
    }

    // Periodic maintenance
    if (this.spinCount % 10 === 0) {
      this.applyDangerDecay();
    }
    if (this.spinCount % 50 === 0) {
      this.pruneWeakRules();
    }
  }

  // ===========================================================================
  // MAIN API: getProtectedNumbers — numbers that should NOT be excluded
  // ===========================================================================

  /**
   * Get a set of numbers that MUST NOT be excluded, based on learned patterns.
   * These are numbers with high danger scores or protected by active rules.
   *
   * @param context - The current prediction context
   * @returns Set of numbers that should be protected from exclusion
   */
  getProtectedNumbers(context: ExclusionContext): Set<number> {
    const protected_set = new Set<number>();

    // 1. Protect numbers with high danger scores
    for (const [num, profile] of this.numberProfiles.entries()) {
      if (profile.dangerScore >= 0.5 || profile.emaDanger >= 0.4) {
        if (context.predictedDozens.includes(getDozen(num))) {
          protected_set.add(num);
        }
      }
    }

    // 1b. HARD-PROTECT numbers with very high EXTERNAL danger (cross-session learning)
    // If a number has historically hit >35% of the time when excluded (across
    // ALL sessions, persisted in Supabase), NEVER exclude it again. This is
    // the user's core requirement: "removed numbers should not hit next spin."
    for (const [num, extDanger] of this.externalDangerBoost.entries()) {
      if (extDanger >= 0.35 && context.predictedDozens.includes(getDozen(num))) {
        protected_set.add(num);
      }
    }

    // 2. Apply context-aware exclusion rules
    const contextKey = this.hashContext(context);
    for (const rule of this.exclusionRules) {
      if (contextKey.includes(rule.contextPattern) && rule.confidence >= 0.3) {
        for (const num of rule.protectedNumbers) {
          if (context.predictedDozens.includes(getDozen(num))) {
            protected_set.add(num);
            rule.activations++;
          }
        }
      }
    }

    // 3. Protect numbers with high Markov transition probability from recent numbers
    if (context.lastNumbers.length > 0) {
      const lastNum = context.lastNumbers[context.lastNumbers.length - 1];
      const transitions = this.numberTransitions.get(lastNum);
      if (transitions) {
        const total = this.numberTransitionTotal.get(lastNum) || 0;
        if (total >= 5) {
          for (const [nextNum, count] of transitions.entries()) {
            const probability = count / total;
            if (probability > 0.05 && context.predictedDozens.includes(getDozen(nextNum))) {
              // This number has >5% chance of following the last number → protect it
              protected_set.add(nextNum);
            }
          }
        }
      }
    }

    // 4. Protect "hot" numbers (frequently appearing in recent spins)
    for (const [num, freq] of this.recentNumberFreq.entries()) {
      const expectedFreq = this.freqWindow / 37;
      if (freq > expectedFreq * 2 && context.predictedDozens.includes(getDozen(num))) {
        // This number appears 2x more than expected → protect it
        protected_set.add(num);
      }
    }

    // 5. Protect wheel neighbors of the last 2 numbers
    if (context.lastNumbers.length >= 1) {
      const lastNum = context.lastNumbers[context.lastNumbers.length - 1];
      for (const neighbor of getWheelNeighbors(lastNum, this.neighborProtectSpread)) {
        if (context.predictedDozens.includes(getDozen(neighbor))) {
          protected_set.add(neighbor);
        }
      }
    }
    if (context.lastNumbers.length >= 2) {
      const secondLast = context.lastNumbers[context.lastNumbers.length - 2];
      for (const neighbor of getWheelNeighbors(secondLast, 2)) {
        if (context.predictedDozens.includes(getDozen(neighbor))) {
          protected_set.add(neighbor);
        }
      }
    }

    return protected_set;
  }

  // ===========================================================================
  // MAIN API: getAdaptiveExclusionCount — how many numbers to exclude
  // ===========================================================================

  /**
   * Calculate the optimal number of numbers to exclude based on current conditions.
   * When the system is struggling (high exclusion hit rate, losing streaks),
   * it excludes FEWER numbers to reduce risk.
   * When the system is confident, it can exclude MORE for higher profit.
   */
  getAdaptiveExclusionCount(context: ExclusionContext): number {
    // Base count
    let count = this.defaultExclusions;

    // Factor 1: Recent exclusion hit rate
    const recentHitRate = this.getRecentExclusionHitRate();
    if (recentHitRate > 0.3) {
      // More than 30% of recent exclusions hit → very dangerous → exclude fewer
      count = Math.max(this.minExclusions, count - 3);
    } else if (recentHitRate > 0.2) {
      count = Math.max(this.minExclusions, count - 2);
    } else if (recentHitRate > 0.1) {
      count = Math.max(this.minExclusions, count - 1);
    } else if (recentHitRate < 0.05) {
      // Very low hit rate → system is accurate → can be more aggressive
      count = Math.min(this.maxExclusions, count + 1);
    }

    // Factor 2: Consecutive misses
    if (context.consecutiveMisses >= 3) {
      count = Math.max(this.minExclusions, count - 2);
    } else if (context.consecutiveMisses >= 2) {
      count = Math.max(this.minExclusions, count - 1);
    }

    // Factor 3: Confidence
    if (context.confidence < 0.4) {
      count = Math.max(this.minExclusions, count - 2);
    } else if (context.confidence < 0.5) {
      count = Math.max(this.minExclusions, count - 1);
    }

    // Factor 4: Entropy (high entropy = random = harder to predict = be conservative)
    if (context.entropyLevel === 'high') {
      count = Math.max(this.minExclusions, count - 2);
    } else if (context.entropyLevel === 'medium') {
      count = Math.max(this.minExclusions, count - 1);
    }

    return Math.max(this.minExclusions, Math.min(this.maxExclusions, count));
  }

  // ===========================================================================
  // MAIN API: scoreNumberDanger — how dangerous is it to exclude this number?
  // ===========================================================================

  /**
   * Score a number for exclusion DANGER (not satisfaction).
   * Higher danger = more risky to exclude = should KEEP this number.
   * Lower danger = safer to exclude.
   *
   * This replaces the old "satisfaction score" approach with a much more
   * sophisticated analysis that considers:
   * - Historical danger profile
   * - Number-level Markov transitions
   * - Wheel neighbor proximity
   * - Frequency analysis
   * - Dozen-level due-ness
   * - Context-specific rules
   */
  scoreNumberDanger(
    num: number,
    context: ExclusionContext,
    additionalSignals?: {
      dozenDueScore?: number;
      dozenGap?: number;
      numberGap?: number;
      numberFreq20?: number;
      numberFreq5?: number;
      appearedLast3?: boolean;
      dozenBayesianProb?: number;
    }
  ): number {
    const profile = this.numberProfiles.get(num);
    const baseDanger = profile ? profile.emaDanger : 0;

    let danger = baseDanger * 0.35; // 35% weight from learned danger (increased from 30%)

    // Signal 0: External danger boost from Supabase (cross-session persistence)
    // These scores track how often each number hit when excluded across ALL
    // sessions. They survive restarts and are shared across devices. A number
    // with a high external danger score (e.g. 0.6) has historically hit 60%+
    // of the time when excluded — we must NOT suggest it as a removed number.
    const externalDanger = this.externalDangerBoost.get(num) || 0;
    if (externalDanger > 0) {
      // Weight: up to 25% extra danger from cross-session learning.
      // Numbers with danger >= 0.5 are effectively blocked from exclusion.
      danger += externalDanger * 0.25;
    }

    // Signal 1: Number-level Markov transition probability (1st order)
    if (context.lastNumbers.length > 0) {
      const lastNum = context.lastNumbers[context.lastNumbers.length - 1];
      const transitions = this.numberTransitions.get(lastNum);
      const total = this.numberTransitionTotal.get(lastNum) || 0;
      if (transitions && total >= 3) {
        const count = transitions.get(num) || 0;
        const probability = count / total;
        // Higher transition probability → more dangerous to exclude
        danger += Math.min(probability * 4, 1.0) * 0.20; // 20% weight (increased multiplier)
      }
    }

    // Signal 2: Second-order Markov (2nd last → last → this)
    if (context.lastNumbers.length >= 2) {
      const secondLast = context.lastNumbers[context.lastNumbers.length - 2];
      const lastNum = context.lastNumbers[context.lastNumbers.length - 1];
      // Check if secondLast → num has high probability
      const transitions = this.numberTransitions.get(secondLast);
      const total = this.numberTransitionTotal.get(secondLast) || 0;
      let probability = 0; // declared outside so it's accessible in the dual-confirm check below
      if (transitions && total >= 3) {
        const count = transitions.get(num) || 0;
        probability = count / total;
        danger += Math.min(probability * 3, 1.0) * 0.10; // 10% weight (increased multiplier)
      }
      // Also check: what usually follows lastNum when secondLast came before it?
      // Cross-reference both transitions for stronger signal
      const transFromLast = this.numberTransitions.get(lastNum);
      const totalFromLast = this.numberTransitionTotal.get(lastNum) || 0;
      if (transFromLast && totalFromLast >= 3) {
        const countFromLast = transFromLast.get(num) || 0;
        const probFromLast = countFromLast / totalFromLast;
        // If BOTH transitions point to this number, it's very dangerous to exclude
        if (probability > 0.03 && probFromLast > 0.03) {
          danger += 0.08; // Extra 8% for dual confirmation
        }
      }
    }

    // Signal 3: Wheel neighbor proximity to recent numbers
    if (context.lastNumbers.length > 0) {
      const lastNum = context.lastNumbers[context.lastNumbers.length - 1];
      const neighbors = getWheelNeighbors(lastNum, 5);
      const neighborIdx = neighbors.indexOf(num);
      if (neighborIdx >= 0) {
        // Closer to the last number on the wheel = higher danger
        const closeness = 1 - (neighborIdx / neighbors.length);
        danger += closeness * 0.15; // 15% weight
      }
      // Also check second-to-last number's wheel neighbors
      if (context.lastNumbers.length >= 2) {
        const secondLast = context.lastNumbers[context.lastNumbers.length - 2];
        const neighbors2 = getWheelNeighbors(secondLast, 3);
        const neighborIdx2 = neighbors2.indexOf(num);
        if (neighborIdx2 >= 0) {
          danger += (1 - neighborIdx2 / neighbors2.length) * 0.06; // Extra 6% for dual proximity
        }
      }
    }

    // Signal 4: Recent frequency (hot numbers are dangerous to exclude)
    const recentFreq = this.recentNumberFreq.get(num) || 0;
    const expectedFreq = this.freqWindow / 37;
    const freqRatio = recentFreq / Math.max(expectedFreq, 0.01);
    if (freqRatio > 1.5) {
      danger += Math.min((freqRatio - 1.5) * 0.4, 0.5) * 0.12; // 12% weight (increased from 10%)
    } else if (freqRatio > 1.0) {
      danger += 0.03; // Even slightly hot numbers are risky
    }

    // Signal 5: Number gap (due numbers are VERY dangerous to exclude)
    if (additionalSignals) {
      const numGap = additionalSignals.numberGap ?? 0;
      if (numGap > 20) {
        // Extremely overdue → VERY dangerous to exclude
        danger += 0.20; // Increased from 0.15
      } else if (numGap > 15) {
        danger += 0.15;
      } else if (numGap > 10) {
        danger += 0.10; // Increased from 0.08
      } else if (numGap > 6) {
        danger += 0.05;
      }
    }

    // Signal 6: Dozen-level due-ness (inverted - if dozen is due, its numbers are dangerous to exclude)
    if (additionalSignals) {
      const dueScore = additionalSignals.dozenDueScore ?? 0;
      if (dueScore > 7) {
        danger += 0.15; // Increased from 0.10
      } else if (dueScore > 5) {
        danger += 0.10;
      } else if (dueScore > 2) {
        danger += 0.05;
      }

      const dGap = additionalSignals.dozenGap ?? 0;
      if (dGap > 10) {
        danger += 0.12; // Increased from 0.08
      } else if (dGap > 8) {
        danger += 0.08;
      } else if (dGap > 5) {
        danger += 0.04;
      }

      // Bayesian probability (high = dangerous to exclude)
      const bayesProb = additionalSignals.dozenBayesianProb ?? 0.33;
      if (bayesProb > 0.4) {
        danger += (bayesProb - 0.33) * 0.20; // Increased from 0.15
      } else if (bayesProb > 0.35) {
        danger += 0.03;
      }
    }

    // Signal 7: Appeared in last 3 spins (repeat bias - numbers sometimes cluster)
    if (additionalSignals?.appearedLast3) {
      // Numbers that just appeared are MORE likely to appear again
      // due to dealer signature / bias. Don't exclude them.
      danger += 0.12; // Increased from 0.08
    }

    // Signal 8: Very recent frequency (appeared in last 5)
    if (additionalSignals) {
      const freq5 = additionalSignals.numberFreq5 ?? 0;
      if (freq5 > 0) {
        danger += freq5 * 0.06; // Increased from 0.05
      }
    }

    // Signal 9: Appeared in last 2 spins (STRONG repeat bias)
    if (context.lastNumbers.length >= 1 && context.lastNumbers[context.lastNumbers.length - 1] === num) {
      danger += 0.15; // Last spin = very high repeat probability
    }
    if (context.lastNumbers.length >= 2 && context.lastNumbers[context.lastNumbers.length - 2] === num) {
      danger += 0.08; // Second-to-last = moderate repeat probability
    }

    // Signal 10: Consecutive misses penalty — when we're on a miss streak,
    // be MORE cautious about excluding anything
    if (context.consecutiveMisses >= 3) {
      // During losing streaks, ALL numbers are slightly more dangerous
      // because our predictions are less reliable
      danger += 0.05;
    }

    // Signal 11: Sector analysis — numbers in the same wheel sector as recent hits
    // European wheel sectors: each sector is ~1/3 of the wheel
    const numSector = this.getWheelSector(num);
    if (context.lastNumbers.length > 0) {
      const lastSector = this.getWheelSector(context.lastNumbers[context.lastNumbers.length - 1]);
      if (numSector === lastSector) {
        danger += 0.06; // Same sector = slight dealer bias correlation
      }
    }

    return Math.min(danger, 1.0);
  }

  /** Get the wheel sector (1/3 of the wheel) for a number */
  private getWheelSector(num: number): number {
    // European wheel order
    const wheelOrder = [0,32,15,19,4,21,2,25,17,34,6,27,13,36,11,30,8,23,10,5,24,16,33,1,20,14,31,9,22,18,29,7,28,12,35,3,26];
    const idx = wheelOrder.indexOf(num);
    if (idx < 0) return 0;
    if (idx <= 12) return 1;
    if (idx <= 24) return 2;
    return 3;
  }

  // ===========================================================================
  // Learning Methods
  // ===========================================================================

  /**
   * Learn from an exclusion HIT — an excluded number actually appeared.
   * This is the most important learning signal.
   */
  private learnFromExclusionHit(
    hitNumber: number,
    excludedNumbers: number[],
    context: ExclusionContext
  ): void {
    // 1. Boost danger score for the hit number
    const profile = this.getOrCreateProfile(hitNumber);
    profile.excludedHitCount++;
    profile.dangerScore = Math.min(1.0, profile.dangerScore + this.dangerBoostOnHit);
    profile.emaDanger = 0.7 * profile.dangerScore + 0.3 * profile.emaDanger;
    profile.lastDangerousExclusion = this.spinCount;

    // 2. Propagate danger to wheel neighbors
    for (const neighbor of profile.wheelNeighbors) {
      const neighborProfile = this.getOrCreateProfile(neighbor);
      neighborProfile.dangerScore = Math.min(
        1.0,
        neighborProfile.dangerScore + this.dangerBoostOnHit * this.neighborProtectFraction
      );
      neighborProfile.emaDanger = 0.7 * neighborProfile.dangerScore + 0.3 * neighborProfile.emaDanger;
    }

    // 3. Propagate danger to same-dozen neighbors
    const hitDozen = getDozen(hitNumber);
    if (hitDozen > 0) {
      for (const n of getDozenNumbers(hitDozen)) {
        if (n !== hitNumber) {
          const dProfile = this.getOrCreateProfile(n);
          dProfile.dangerScore = Math.min(1.0, dProfile.dangerScore + this.dangerBoostOnHit * 0.05);
          dProfile.emaDanger = 0.7 * dProfile.dangerScore + 0.3 * dProfile.emaDanger;
        }
      }
    }

    // 4. Create an exclusion rule for this context
    const contextKey = this.hashContext(context);
    const existingRule = this.exclusionRules.find(r => r.contextPattern === contextKey);
    if (existingRule) {
      if (!existingRule.protectedNumbers.includes(hitNumber)) {
        existingRule.protectedNumbers.push(hitNumber);
      }
      existingRule.confidence = Math.min(1.0, existingRule.confidence + 0.2);
    } else {
      this.exclusionRules.push({
        contextPattern: contextKey,
        protectedNumbers: [hitNumber, ...profile.wheelNeighbors.filter(n => context.predictedDozens.includes(getDozen(n)))],
        activations: 0,
        saves: 0,
        confidence: 0.5,
        createdAt: this.spinCount,
      });
    }

    // 5. Slightly boost danger for ALL excluded numbers in this round
    // (if the algorithm excluded wrong numbers once, it might do it again)
    for (const num of excludedNumbers) {
      if (num !== hitNumber) {
        const eProfile = this.getOrCreateProfile(num);
        eProfile.dangerScore = Math.min(1.0, eProfile.dangerScore + 0.05);
        eProfile.emaDanger = 0.7 * eProfile.dangerScore + 0.3 * eProfile.emaDanger;
      }
    }
  }

  /**
   * Learn from a safe exclusion — no excluded number hit.
   * Mildly reduce danger scores for the excluded numbers.
   */
  private learnFromSafeExclusion(
    excludedNumbers: number[],
    _actualNumber: number
  ): void {
    this.totalSaves++;
    for (const num of excludedNumbers) {
      const profile = this.getOrCreateProfile(num);
      profile.excludedSafeCount++;
      profile.dangerScore = Math.max(0, profile.dangerScore - this.dangerReduceOnSafe);
      profile.emaDanger = 0.7 * profile.dangerScore + 0.3 * profile.emaDanger;
    }

    // Update rule saves
    for (const rule of this.exclusionRules) {
      // If this rule's protected numbers overlap with excluded numbers, it didn't save us
      // If it doesn't overlap, it means the rule correctly identified safe-to-exclude numbers
      const overlap = rule.protectedNumbers.some(n => excludedNumbers.includes(n));
      if (!overlap) {
        rule.saves++;
      }
    }
  }

  // ===========================================================================
  // Number-level Markov Chain
  // ===========================================================================

  private updateNumberMarkov(lastNumbers: number[], actualNumber: number): void {
    if (lastNumbers.length === 0) return;

    // 1st order: last number → actual number
    const lastNum = lastNumbers[lastNumbers.length - 1];
    if (lastNum > 0 && actualNumber > 0) {
      if (!this.numberTransitions.has(lastNum)) {
        this.numberTransitions.set(lastNum, new Map());
      }
      const transitions = this.numberTransitions.get(lastNum)!;
      transitions.set(actualNumber, (transitions.get(actualNumber) || 0) + 1);
      this.numberTransitionTotal.set(lastNum, (this.numberTransitionTotal.get(lastNum) || 0) + 1);
    }
  }

  // ===========================================================================
  // Recent Frequency Tracking
  // ===========================================================================

  private updateRecentFrequency(actualNumber: number): void {
    this.recentNumberFreq.set(actualNumber, (this.recentNumberFreq.get(actualNumber) || 0) + 1);

    // Decay all frequencies to maintain recency
    if (this.spinCount % this.freqWindow === 0) {
      for (const [num, freq] of this.recentNumberFreq.entries()) {
        const decayed = freq * 0.9;
        if (decayed < 0.1) {
          this.recentNumberFreq.delete(num);
        } else {
          this.recentNumberFreq.set(num, decayed);
        }
      }
    }
  }

  // ===========================================================================
  // Maintenance Methods
  // ===========================================================================

  /** Apply decay to danger scores so old mistakes fade over time */
  private applyDangerDecay(): void {
    for (const profile of this.numberProfiles.values()) {
      // Only decay if the danger isn't from a very recent hit
      const age = this.spinCount - profile.lastDangerousExclusion;
      if (age > 20) { // Don't decay very recent dangers
        profile.dangerScore *= this.dangerDecayRate;
        profile.emaDanger *= this.dangerDecayRate;
      }
    }
  }

  /** Remove weak exclusion rules that haven't been useful */
  private pruneWeakRules(): void {
    const maxRules = 50;
    this.exclusionRules = this.exclusionRules.filter(rule => {
      // Keep rules that have been activated and are confident
      if (rule.confidence < 0.1) return false;
      if (rule.activations === 0 && this.spinCount - rule.createdAt > 100) return false;
      return true;
    });

    // If too many rules, keep the most confident ones
    if (this.exclusionRules.length > maxRules) {
      this.exclusionRules.sort((a, b) => b.confidence - a.confidence);
      this.exclusionRules = this.exclusionRules.slice(0, maxRules);
    }
  }

  // ===========================================================================
  // Utility Methods
  // ===========================================================================

  private getOrCreateProfile(num: number): NumberDangerProfile {
    let profile = this.numberProfiles.get(num);
    if (!profile) {
      profile = {
        number: num,
        excludedHitCount: 0,
        excludedSafeCount: 0,
        dangerScore: 0.0,
        lastDangerousExclusion: -1,
        emaDanger: 0.0,
        wheelNeighbors: getWheelNeighbors(num, this.neighborProtectSpread),
      };
      this.numberProfiles.set(num, profile);
    }
    return profile;
  }

  private hashContext(context: ExclusionContext): string {
    const lastNums = context.lastNumbers.slice(-2).join(',');
    return `d${context.predictedDozens.join(',')}_l${lastNums}_e${context.entropyLevel}`;
  }

  /** Get the recent exclusion hit rate (0.0 - 1.0) */
  getRecentExclusionHitRate(): number {
    if (this.recentExclusionResults.length === 0) return 0;
    const hits = this.recentExclusionResults.filter(r => r).length;
    return hits / this.recentExclusionResults.length;
  }

  /** Get metrics for diagnostics */
  getMetrics(): {
    totalExclusions: number;
    totalHits: number;
    totalSaves: number;
    recentHitRate: number;
    activeRules: number;
    highDangerNumbers: number[];
    averageDanger: number;
  } {
    const highDanger: number[] = [];
    let totalDanger = 0;
    for (const [num, profile] of this.numberProfiles.entries()) {
      totalDanger += profile.dangerScore;
      if (profile.dangerScore >= 0.5) {
        highDanger.push(num);
      }
    }
    return {
      totalExclusions: this.totalExclusions,
      totalHits: this.totalHits,
      totalSaves: this.totalSaves,
      recentHitRate: this.getRecentExclusionHitRate(),
      activeRules: this.exclusionRules.length,
      highDangerNumbers: highDanger,
      averageDanger: this.numberProfiles.size > 0 ? totalDanger / this.numberProfiles.size : 0,
    };
  }

  // ===========================================================================
  // Serialization
  // ===========================================================================

  getState(): ExclusionLearnerState {
    const profiles: Record<number, NumberDangerProfile> = {};
    for (const [num, profile] of this.numberProfiles.entries()) {
      profiles[num] = { ...profile, wheelNeighbors: [...profile.wheelNeighbors] };
    }
    return {
      numberProfiles: profiles,
      exclusionRules: this.exclusionRules.map(r => ({ ...r, protectedNumbers: [...r.protectedNumbers] })),
      totalExclusions: this.totalExclusions,
      totalHits: this.totalHits,
      totalSaves: this.totalSaves,
      recentHitRate: this.getRecentExclusionHitRate(),
    };
  }

  restore(state: ExclusionLearnerState): void {
    this.numberProfiles.clear();
    for (const [num, profile] of Object.entries(state.numberProfiles)) {
      this.numberProfiles.set(Number(num), {
        ...profile,
        wheelNeighbors: [...(profile.wheelNeighbors || getWheelNeighbors(Number(num), this.neighborProtectSpread))],
      });
    }
    this.exclusionRules = state.exclusionRules.map(r => ({
      ...r,
      protectedNumbers: [...r.protectedNumbers],
    }));
    this.totalExclusions = state.totalExclusions;
    this.totalHits = state.totalHits;
    this.totalSaves = state.totalSaves;
  }

  /** Get number transitions map for serialization */
  getNumberTransitionsState(): Record<string, Record<string, number>> {
    const result: Record<string, Record<string, number>> = {};
    for (const [fromNum, transitions] of this.numberTransitions.entries()) {
      const transObj: Record<string, number> = {};
      for (const [toNum, count] of transitions.entries()) {
        transObj[String(toNum)] = count;
      }
      result[String(fromNum)] = transObj;
    }
    return result;
  }

  /** Restore number transitions */
  restoreNumberTransitions(data: Record<string, Record<string, number>>): void {
    this.numberTransitions.clear();
    this.numberTransitionTotal.clear();
    for (const [fromNum, transitions] of Object.entries(data)) {
      const transMap = new Map<number, number>();
      let total = 0;
      for (const [toNum, count] of Object.entries(transitions)) {
        transMap.set(Number(toNum), count);
        total += count;
      }
      this.numberTransitions.set(Number(fromNum), transMap);
      this.numberTransitionTotal.set(Number(fromNum), total);
    }
  }

  /** Reset all state */
  reset(): void {
    this.numberProfiles.clear();
    this.exclusionRules = [];
    this.totalExclusions = 0;
    this.totalHits = 0;
    this.totalSaves = 0;
    this.spinCount = 0;
    this.recentExclusionResults = [];
    this.numberTransitions.clear();
    this.numberTransitionTotal.clear();
    this.recentNumberFreq.clear();

    // Re-initialize profiles
    for (let n = 0; n <= 36; n++) {
      this.numberProfiles.set(n, {
        number: n,
        excludedHitCount: 0,
        excludedSafeCount: 0,
        dangerScore: 0.0,
        lastDangerousExclusion: -1,
        emaDanger: 0.0,
        wheelNeighbors: getWheelNeighbors(n, this.neighborProtectSpread),
      });
    }
  }
}
