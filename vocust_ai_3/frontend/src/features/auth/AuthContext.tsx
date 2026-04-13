import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type PropsWithChildren,
} from "react";

import { httpClient, setAuthToken } from "../../services/http";
import type { HotelSummary, LoginResponse } from "../../types/auth";
import { loadStoredSession, persistSession } from "./authStorage";

interface LoginFormValues {
  email: string;
  password: string;
}

interface AuthContextValue {
  isAuthenticated: boolean;
  isReady: boolean;
  token: string | null;
  user: LoginResponse["user"] | null;
  hotels: HotelSummary[];
  currentHotel: HotelSummary | null;
  signIn: (values: LoginFormValues) => Promise<void>;
  signOut: () => void;
  setCurrentHotelByCode: (hotelCode: string) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: PropsWithChildren) {
  const [session, setSession] = useState<LoginResponse | null>(() => loadStoredSession());
  const [isReady, setIsReady] = useState(false);

  useEffect(() => {
    setAuthToken(session?.access_token ?? null, session?.current_hotel.code ?? null);
    setIsReady(true);
  }, [session]);

  const signIn = async (values: LoginFormValues) => {
    const response = await httpClient.post<LoginResponse>("/auth/login", values);
    const nextSession = response.data;
    setAuthToken(nextSession.access_token, nextSession.current_hotel.code);
    persistSession(nextSession);
    setSession(nextSession);
  };

  const signOut = () => {
    persistSession(null);
    setSession(null);
    setAuthToken(null, null);
  };

  const setCurrentHotelByCode = (hotelCode: string) => {
    if (!session) {
      return;
    }

    const selectedHotel =
      session.hotels.find((hotel) => hotel.code === hotelCode) ?? session.current_hotel;

    const nextSession: LoginResponse = {
      ...session,
      current_hotel: selectedHotel,
    };

    persistSession(nextSession);
    setSession(nextSession);
    setAuthToken(nextSession.access_token, selectedHotel.code);
  };

  const value = useMemo<AuthContextValue>(
    () => ({
      isAuthenticated: Boolean(session?.access_token),
      isReady,
      token: session?.access_token ?? null,
      user: session?.user ?? null,
      hotels: session?.hotels ?? [],
      currentHotel: session?.current_hotel ?? null,
      signIn,
      signOut,
      setCurrentHotelByCode,
    }),
    [isReady, session]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);

  if (!context) {
    throw new Error("useAuth must be used within AuthProvider");
  }

  return context;
}
