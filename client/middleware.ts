import { NextResponse, type NextRequest } from 'next/server';

/**
 * The map used to live at `/`. Keep every existing share link working after the
 * landing page moved there, without teaching the marketing page about areas.
 */
export function middleware(request: NextRequest) {
  if (request.nextUrl.pathname === '/') {
    if (request.nextUrl.searchParams.has('area') || request.nextUrl.searchParams.has('workspace_project')) {
      const url = request.nextUrl.clone();
      url.pathname = '/app';
      return NextResponse.redirect(url);
    }
    // The commercial page lives at /home so it can be rebuilt independently of
    // the application route. The visitor still sees the root URL.
    return NextResponse.rewrite(new URL('/home', request.url));
  }
  return NextResponse.next();
}

export const config = { matcher: '/' };
