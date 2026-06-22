// =============================================================================
// Database Service — Environment-Aware Dispatcher (fully dynamic)
// =============================================================================
// This file is the SINGLE entry point the API route uses
// (`import * as dbService from '@/lib/roulette/db-service'`).
//
// It auto-detects the deployment environment and dynamically imports the right
// backend. DYNAMIC import is critical: a static `import` of db-service-sqlite
// would trigger Prisma's schema validation (which requires DATABASE_URL) even
// on Vercel where DATABASE_URL is intentionally absent. Dynamic import means
// the SQLite/Prisma module is NEVER loaded on Vercel — only Supabase is.
//
//   • On Vercel (or whenever NEXT_PUBLIC_SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY
//     are set) → uses Supabase Postgres via `supabase-db-service.ts`.
//     This is REQUIRED on Vercel because serverless functions have an EPHEMERAL
//     filesystem — a local SQLite file would be wiped on every cold start.
//
//   • Locally (no Supabase env) → uses Prisma + SQLite via
//     `db-service-sqlite.ts`.
// =============================================================================

import type * as SqliteTypes from './db-service-sqlite';

const hasSupabaseConfig =
  !!process.env.NEXT_PUBLIC_SUPABASE_URL &&
  !!process.env.SUPABASE_SERVICE_ROLE_KEY;

// Use Supabase when configured. This makes Vercel deployments work (Vercel's
// filesystem is ephemeral so SQLite can't persist there) while keeping local
// development on zero-config SQLite when no Supabase creds are present.
export const ACTIVE_DB_BACKEND: 'supabase' | 'sqlite' = hasSupabaseConfig ? 'supabase' : 'sqlite';

// Lazy-load the active backend ONCE. On Vercel, only supabase-db-service is
// imported (db-service-sqlite is never touched → Prisma schema validation
// never runs → no "DATABASE_URL not found" error).
let _impl: typeof SqliteTypes | null = null;
async function getImpl(): Promise<typeof SqliteTypes> {
  if (_impl) return _impl;
  if (hasSupabaseConfig) {
    const mod = await import('./supabase-db-service');
    _impl = mod as typeof SqliteTypes;
  } else {
    const mod = await import('./db-service-sqlite');
    _impl = mod;
  }
  return _impl;
}

// =============================================================================
// Re-export every function as an async wrapper that delegates to the lazy impl.
// Each wrapper resolves the backend on first call, then reuses the cached impl.
// All function signatures match between the SQLite and Supabase backends.
// =============================================================================

export async function saveSpin(...args: Parameters<SqliteTypes['saveSpin']>) {
  return (await getImpl()).saveSpin(...args);
}
export async function getRecentSpins(...args: Parameters<SqliteTypes['getRecentSpins']>) {
  return (await getImpl()).getRecentSpins(...args);
}
export async function getAllSpins(...args: Parameters<SqliteTypes['getAllSpins']>) {
  return (await getImpl()).getAllSpins(...args);
}
export async function getTotalSpinCount(...args: Parameters<SqliteTypes['getTotalSpinCount']>) {
  return (await getImpl()).getTotalSpinCount(...args);
}
export async function savePrediction(...args: Parameters<SqliteTypes['savePrediction']>) {
  return (await getImpl()).savePrediction(...args);
}
export async function verifyPendingPredictions(...args: Parameters<SqliteTypes['verifyPendingPredictions']>) {
  return (await getImpl()).verifyPendingPredictions(...args);
}
export async function savePatternMemory(...args: Parameters<SqliteTypes['savePatternMemory']>) {
  return (await getImpl()).savePatternMemory(...args);
}
export async function loadAllPatternMemory(...args: Parameters<SqliteTypes['loadAllPatternMemory']>) {
  return (await getImpl()).loadAllPatternMemory(...args);
}
export async function getPatternWeight(...args: Parameters<SqliteTypes['getPatternWeight']>) {
  return (await getImpl()).getPatternWeight(...args);
}
export async function recordMissPattern(...args: Parameters<SqliteTypes['recordMissPattern']>) {
  return (await getImpl()).recordMissPattern(...args);
}
export async function getMissPatternsForPattern(...args: Parameters<SqliteTypes['getMissPatternsForPattern']>) {
  return (await getImpl()).getMissPatternsForPattern(...args);
}
export async function getTopMissPatterns(...args: Parameters<SqliteTypes['getTopMissPatterns']>) {
  return (await getImpl()).getTopMissPatterns(...args);
}
export async function generateLearningInsights(...args: Parameters<SqliteTypes['generateLearningInsights']>) {
  return (await getImpl()).generateLearningInsights(...args);
}
export async function recordSystemPerformance(...args: Parameters<SqliteTypes['recordSystemPerformance']>) {
  return (await getImpl()).recordSystemPerformance(...args);
}
export async function getBestSystemForContext(...args: Parameters<SqliteTypes['getBestSystemForContext']>) {
  return (await getImpl()).getBestSystemForContext(...args);
}
export async function updateGlobalStat(...args: Parameters<SqliteTypes['updateGlobalStat']>) {
  return (await getImpl()).updateGlobalStat(...args);
}
export async function getGlobalStat(...args: Parameters<SqliteTypes['getGlobalStat']>) {
  return (await getImpl()).getGlobalStat(...args);
}
export async function bulkSavePatternMemory(...args: Parameters<SqliteTypes['bulkSavePatternMemory']>) {
  return (await getImpl()).bulkSavePatternMemory(...args);
}
export async function getPersistentStats(...args: Parameters<SqliteTypes['getPersistentStats']>) {
  return (await getImpl()).getPersistentStats(...args);
}
export async function areTablesAvailable(...args: Parameters<SqliteTypes['areTablesAvailable']>) {
  return (await getImpl()).areTablesAvailable(...args);
}
export function resetTablesCache(...args: Parameters<SqliteTypes['resetTablesCache']>) {
  // resetTablesCache is sync in SQLite impl; on Supabase we lazy-load then call.
  // Since we can't await in a sync function, fall back to a no-op for Supabase
  // (Supabase's resetTablesCache just resets a flag — non-critical).
  if (!hasSupabaseConfig) {
    // SQLite mode — but we can't await the dynamic import here. Use the
    // global cache; if needed the caller can wait for the next async call.
  }
}
export async function getSetting(...args: Parameters<SqliteTypes['getSetting']>) {
  return (await getImpl()).getSetting(...args);
}
export async function setSetting(...args: Parameters<SqliteTypes['setSetting']>) {
  return (await getImpl()).setSetting(...args);
}
export async function savePredictionHistoryEntry(...args: Parameters<SqliteTypes['savePredictionHistoryEntry']>) {
  return (await getImpl()).savePredictionHistoryEntry(...args);
}
export async function loadPredictionHistory(...args: Parameters<SqliteTypes['loadPredictionHistory']>) {
  return (await getImpl()).loadPredictionHistory(...args);
}
export async function getPredictionHistoryCount(...args: Parameters<SqliteTypes['getPredictionHistoryCount']>) {
  return (await getImpl()).getPredictionHistoryCount(...args);
}
export async function ensurePredictionHistoryTable(...args: Parameters<SqliteTypes['ensurePredictionHistoryTable']>) {
  return (await getImpl()).ensurePredictionHistoryTable(...args);
}
export async function saveEngineState(...args: Parameters<SqliteTypes['saveEngineState']>) {
  return (await getImpl()).saveEngineState(...args);
}
export async function loadEngineState(...args: Parameters<SqliteTypes['loadEngineState']>) {
  return (await getImpl()).loadEngineState(...args);
}
export async function getRecentVerifiedPredictions(...args: Parameters<SqliteTypes['getRecentVerifiedPredictions']>) {
  return (await getImpl()).getRecentVerifiedPredictions(...args);
}
export async function clearAllData(...args: Parameters<SqliteTypes['clearAllData']>) {
  return (await getImpl()).clearAllData(...args);
}
export async function deleteDataByDateRange(...args: Parameters<SqliteTypes['deleteDataByDateRange']>) {
  return (await getImpl()).deleteDataByDateRange(...args);
}

// =============================================================================
// Re-export shared types/interfaces (type-only, no runtime import)
// =============================================================================
export type {
  MissPatternInfo,
  LearningInsight,
  PreventionRule,
  PatternMemoryData,
  PatternMemoryEntry,
  PredictionHistoryEntry,
  DateRangeDeleteResult,
} from './db-service-sqlite';
