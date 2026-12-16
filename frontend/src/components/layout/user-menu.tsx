import { KeyRound, LogOut, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { useLogout, type Me } from '@/api/queries'
import { Avatar, AvatarFallback } from '@/components/ui/avatar'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'

import { ChangePasswordDialog } from './change-password-dialog'

type UserMenuProps = { me: Me; onOpenSettings: () => void }

export function UserMenu({ me, onOpenSettings }: UserMenuProps) {
  const logout = useLogout()
  const navigate = useNavigate()
  const [passwordOpen, setPasswordOpen] = useState(false)

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" className="h-9 gap-2 px-1.5" aria-label={`Account: ${me.username}`}>
            <Avatar className="size-7">
              <AvatarFallback className="bg-accent text-xs font-medium text-accent-foreground uppercase">
                {me.username.slice(0, 2)}
              </AvatarFallback>
            </Avatar>
            <span className="hidden text-sm font-medium sm:inline">{me.username}</span>
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-56">
          <DropdownMenuLabel className="flex items-center justify-between gap-2">
            <span className="truncate">{me.username}</span>
            {me.is_admin ? <Badge variant="secondary">admin</Badge> : null}
          </DropdownMenuLabel>
          <DropdownMenuSeparator />
          <DropdownMenuGroup>
            <DropdownMenuItem onSelect={onOpenSettings}>
              <SlidersHorizontal />
              Settings
            </DropdownMenuItem>
            {me.is_guest ? null : (
              <DropdownMenuItem onSelect={() => setPasswordOpen(true)}>
                <KeyRound />
                Change password
              </DropdownMenuItem>
            )}
          </DropdownMenuGroup>
          {me.is_guest ? null : (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                onSelect={() => logout.mutate(undefined, { onSettled: () => void navigate('/login') })}
              >
                <LogOut />
                Sign out
              </DropdownMenuItem>
            </>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
      <ChangePasswordDialog open={passwordOpen} onOpenChange={setPasswordOpen} />
    </>
  )
}
