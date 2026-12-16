import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { ApiError, api, setCsrfToken, toApiError, unwrap, type Schemas } from './client'

export type Me = Schemas['Me']
export type Settings = Schemas['Settings']
export type SettingsUpdate = Schemas['SettingsUpdate']
export type ServiceStatus = Schemas['ServiceStatus']

export const queryKeys = {
  me: ['me'] as const,
  settings: ['settings'] as const,
  status: ['status'] as const,
}

/** The signed-in user, or `null` when nobody is (a 401 is an answer, not an error). */
export function useMe() {
  return useQuery({
    queryKey: queryKeys.me,
    queryFn: async (): Promise<Me | null> => {
      const result = await api.GET('/api/me')
      if (result.response.status === 401) {
        setCsrfToken(null)
        return null
      }
      const me = unwrap(result)
      setCsrfToken(me.csrf_token)
      return me
    },
    retry: (count, error) => !(error instanceof ApiError) && count < 2,
    staleTime: Infinity,
  })
}

export function useLogin() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (body: Schemas['LoginRequest']) => unwrap(await api.POST('/api/auth/login', { body })),
    onSuccess: (me) => {
      setCsrfToken(me.csrf_token)
      queryClient.clear()
      queryClient.setQueryData(queryKeys.me, me)
    },
  })
}

export function useLogout() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async () => {
      const result = await api.POST('/api/auth/logout')
      if (!result.response.ok && result.response.status !== 401)
        throw toApiError(result.response, result.error)
    },
    onSettled: () => {
      setCsrfToken(null)
      queryClient.clear()
      queryClient.setQueryData(queryKeys.me, null)
    },
  })
}

export function useChangePassword() {
  return useMutation({
    mutationFn: async (body: Schemas['PasswordChangeRequest']) => {
      const result = await api.POST('/api/me/password', { body })
      if (!result.response.ok) throw toApiError(result.response, result.error)
    },
  })
}

export function useSettings() {
  return useQuery({
    queryKey: queryKeys.settings,
    queryFn: async () => unwrap(await api.GET('/api/settings')),
  })
}

export function useUpdateSettings() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (body: SettingsUpdate) => unwrap(await api.PATCH('/api/settings', { body })),
    onSuccess: (settings) => {
      queryClient.setQueryData(queryKeys.settings, settings)
      // The Qdrant endpoint may have changed.
      void queryClient.invalidateQueries({ queryKey: queryKeys.status })
    },
  })
}

/** Whether Qdrant and Oxigraph answer, refreshed every 30 s. */
export function useServiceStatus() {
  return useQuery({
    queryKey: queryKeys.status,
    queryFn: async () => unwrap(await api.GET('/api/status')),
    refetchInterval: 30_000,
  })
}
