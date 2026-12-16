import { Home } from 'lucide-react'
import { NavLink, useLocation } from 'react-router'

import { sectionGroups } from '@/app/sections'
import { Brand } from '@/components/brand'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
} from '@/components/ui/sidebar'

export function AppSidebar() {
  const { pathname } = useLocation()

  return (
    <Sidebar collapsible="icon">
      <SidebarHeader className="px-4 pt-5 pb-3 group-data-[collapsible=icon]:hidden">
        <NavLink to="/" aria-label="CogMaps home">
          <Brand />
        </NavLink>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupContent>
            <SidebarMenu>
              <SidebarMenuItem>
                <SidebarMenuButton asChild isActive={pathname === '/'} tooltip="Home">
                  <NavLink to="/" end>
                    <Home />
                    <span>Home</span>
                  </NavLink>
                </SidebarMenuButton>
              </SidebarMenuItem>
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
        {sectionGroups.map((group) => (
          <SidebarGroup key={group.label}>
            <SidebarGroupLabel>{group.label}</SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                {group.sections.map((section) => (
                  <SidebarMenuItem key={section.path}>
                    <SidebarMenuButton
                      asChild
                      isActive={pathname === section.path || pathname.startsWith(`${section.path}/`)}
                      tooltip={section.title}
                    >
                      <NavLink to={section.path}>
                        <section.icon />
                        <span>{section.title}</span>
                      </NavLink>
                    </SidebarMenuButton>
                    {section.available ? null : (
                      <SidebarMenuBadge className="font-mono text-[0.6rem] uppercase tracking-wider text-muted-foreground">
                        soon
                      </SidebarMenuBadge>
                    )}
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        ))}
      </SidebarContent>
      <SidebarFooter className="px-4 pb-4 group-data-[collapsible=icon]:hidden">
        <p className="font-mono text-[0.6rem] uppercase tracking-widest text-muted-foreground">
          © {new Date().getFullYear()} Merlin Intelligence
        </p>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  )
}
