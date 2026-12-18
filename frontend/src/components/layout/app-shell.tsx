import { AlertTriangle, Cpu } from 'lucide-react'
import { useState } from 'react'
import { Outlet, useLocation } from 'react-router'

import { useMe, useSettings } from '@/api/queries'
import { sectionOf } from '@/app/sections'
import { Button } from '@/components/ui/button'
import { Separator } from '@/components/ui/separator'
import { SidebarInset, SidebarProvider, SidebarTrigger } from '@/components/ui/sidebar'

import { AppSidebar } from './app-sidebar'
import { ServiceStatusIndicators } from './service-status'
import { SettingsSheet } from './settings-sheet'
import { UserMenu } from './user-menu'

/** The signed-in layout: navigation, header (status, model, account) and the page. */
export function AppShell() {
  const me = useMe()
  const settings = useSettings()
  const [settingsOpen, setSettingsOpen] = useState(false)
  // The model is only worth showing where it's used; Settings stays in the account menu.
  const showModel = sectionOf(useLocation().pathname)?.usesLlm ?? false

  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset>
        <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-3 border-b bg-background/90 px-4 backdrop-blur">
          <SidebarTrigger className="-ml-1" />
          <Separator orientation="vertical" className="data-vertical:h-5 data-vertical:self-center" />
          <ServiceStatusIndicators />
          <div className="ml-auto flex items-center gap-2">
            {showModel && settings.data ? (
              <Button
                variant="outline"
                size="sm"
                className="hidden gap-2 font-mono text-xs md:inline-flex"
                onClick={() => setSettingsOpen(true)}
                title="Language model used to answer — change it in Settings"
              >
                {settings.data.llm_ready ? (
                  <Cpu className="text-muted-foreground" />
                ) : (
                  <AlertTriangle className="text-warning" />
                )}
                {settings.data.llm_model || 'no model'}
              </Button>
            ) : null}
            {me.data ? <UserMenu me={me.data} onOpenSettings={() => setSettingsOpen(true)} /> : null}
          </div>
        </header>
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-8">
          <Outlet />
        </main>
      </SidebarInset>
      <SettingsSheet open={settingsOpen} onOpenChange={setSettingsOpen} />
    </SidebarProvider>
  )
}
