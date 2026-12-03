import { NextResponse, type NextRequest } from 'next/server';

/**
 * The map used to live at `/`. Keep every existing share link working after the
 * landing page moved there, without teaching the marketing page about areas.
 */
export function middleware(request: NextRequest) {
  if (request.nextUrl.pathname === '/' &&
      (request.nextUrl.searchParams.has('area') || request.nextUrl.searchParams.has('workspace_project'))) {
    const url = request.nextUrl.clone();
    url.pathname = '/app';
    return NextResponse.redirect(url);
  }
  return NextResponse.next();
}

export const config = { matcher: '/' };
