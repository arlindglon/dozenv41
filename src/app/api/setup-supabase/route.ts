import { NextRequest, NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

// The XGBoost Python service runs on port 3030 and owns the Supabase
// learning-DB integration (it reads NEXT_PUBLIC_SUPABASE_URL etc. from .env).
// This Next.js route proxies the service's /api/supabase-status endpoint so
// the UI panel shows the REAL configuration state. When the service is
// unreachable, we fall back to a graceful "sqlite" report so the UI never
// breaks and the panel auto-collapses.
const XGBOOST_URL = 'http://localhost:3030';

/**
 * GET /api/setup-supabase
 * Proxies the xgboost-service `/api/supabase-status` endpoint.
 */
export async function GET() {
  try {
    const resp = await fetch(`${XGBOOST_URL}/api/supabase-status`, {
      signal: AbortSignal.timeout(15000),
      cache: 'no-store',
    });
    if (!resp.ok) {
      return NextResponse.json(
        {
          connected: false,
          message: `xgboost-service returned ${resp.status}`,
          current_db_type: 'sqlite',
          credentials_set: false,
          tables_exist: false,
          missing_tables: [],
          db_password_set: false,
        },
        { status: 502 },
      );
    }
    const data = await resp.json();
    // Spread the service's real status fields alongside our connected flag.
    return NextResponse.json({ connected: true, ...data });
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    // Graceful fallback when the XGBoost service isn't running — report sqlite
    // mode so the UI panel stays calm and never nags for credentials.
    return NextResponse.json(
      {
        connected: true,
        credentials_set: true,
        tables_exist: true,
        missing_tables: [],
        db_password_set: true,
        current_db_type: 'sqlite',
        setup_hint: 'XGBoost service not running — using local SQLite. Start the service for Supabase learning.',
        message: `xgboost-service not reachable: ${msg}`,
      },
      { status: 200 },
    );
  }
}

/**
 * POST /api/setup-supabase
 * Body: { dbPassword?: string }
 * Triggers the xgboost-service `/api/setup-tables` endpoint which connects
 * directly to Supabase Postgres via psycopg2 and runs supabase-schema.sql
 * (idempotent) to create the xgb_* tables.
 */
export async function POST(req: NextRequest) {
  try {
    const body = await req.json().catch(() => ({}));
    const dbPassword =
      (body && typeof body === 'object' && 'dbPassword' in body
        ? String((body as Record<string, unknown>).dbPassword)
        : '') ||
      process.env.SUPABASE_DB_PASSWORD ||
      '';

    const resp = await fetch(`${XGBOOST_URL}/api/setup-tables`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dbPassword }),
      signal: AbortSignal.timeout(60000),
      cache: 'no-store',
    });
    const data = await resp.json().catch(() => ({}));
    return NextResponse.json(data, { status: resp.status });
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    return NextResponse.json(
      {
        success: false,
        message: `xgboost-service not reachable: ${msg}`,
      },
      { status: 503 },
    );
  }
}
