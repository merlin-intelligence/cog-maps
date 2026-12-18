import type { ComponentType, ReactNode } from 'react'
import { createBrowserRouter, type RouteObject } from 'react-router'

import { AppShell } from '@/components/layout/app-shell'
import { NotFoundPage, RouteErrorPage } from '@/pages/error-pages'
import { HomePage } from '@/pages/home-page'
import { LoginPage } from '@/pages/login-page'
import { ManagePage } from '@/pages/manage/manage-page'
import { SectionPlaceholderPage } from '@/pages/section-page'

import { RequireAuth } from './require-auth'
import { allSections } from './sections'

/** The sections rebuilt in the new interface, by path. */
const migratedPages: Record<string, ReactNode> = {
  '/manage': <ManagePage />,
}

/** Heavier pages, loaded on first visit: they bring their own libraries (Markdown…). */
const lazyPages: Record<string, () => Promise<{ Component: ComponentType }>> = {
  '/ask': async () => ({ Component: (await import('@/pages/ask/ask-page')).AskPage }),
  '/graphs': async () => ({ Component: (await import('@/pages/graphs/graphs-page')).GraphsPage }),
  '/corpus/enrich': async () => ({ Component: (await import('@/pages/enrich/enrich-page')).EnrichPage }),
  '/corpus/analyse': async () => ({ Component: (await import('@/pages/corpus/corpus-page')).CorpusPage }),
  '/ontology/explore': async () => ({
    Component: (await import('@/pages/ontology/explore-page')).ExploreOntologyPage,
  }),
  '/ontology/build': async () => ({
    Component: (await import('@/pages/ontology-build/build-page')).BuildOntologyPage,
  }),
}

export const routes: RouteObject[] = [
  { path: '/login', element: <LoginPage />, errorElement: <RouteErrorPage /> },
  {
    path: '/',
    element: (
      <RequireAuth>
        <AppShell />
      </RequireAuth>
    ),
    errorElement: <RouteErrorPage />,
    children: [
      { index: true, element: <HomePage /> },
      // Each section gets its own page as it is migrated (phase 2); until then, a placeholder.
      ...allSections.map((section) => ({
        path: section.path.slice(1),
        ...(lazyPages[section.path]
          ? { lazy: lazyPages[section.path] }
          : { element: migratedPages[section.path] ?? <SectionPlaceholderPage section={section} /> }),
      })),
      { path: '*', element: <NotFoundPage /> },
    ],
  },
]

export function createRouter() {
  return createBrowserRouter(routes)
}
