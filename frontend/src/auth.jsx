// Oturum durumu: kayıtlı kullanıcı, misafir veya henüz seçim yapılmamış.
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "./api";

const AuthContext = createContext(null);
const GUEST_KEY = "ais_misafir";

function readGuest() {
  try {
    return sessionStorage.getItem(GUEST_KEY) === "1";
  } catch {
    return false;
  }
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [guest, setGuestState] = useState(readGuest);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .me()
      .then(setUser)
      .catch(() => setUser(null))
      .finally(() => setLoading(false));
  }, []);

  const setGuest = useCallback((value) => {
    try {
      value ? sessionStorage.setItem(GUEST_KEY, "1") : sessionStorage.removeItem(GUEST_KEY);
    } catch {
      /* depolama kapalıysa yalnız bellekte tut */
    }
    setGuestState(value);
  }, []);

  const login = async (email, password) => {
    const u = await api.login(email, password);
    setUser(u);
    setGuest(false);
    return u;
  };

  const logout = async () => {
    try {
      await api.logout();
    } finally {
      setUser(null);
      setGuest(false);
    }
  };

  return (
    <AuthContext.Provider value={{ user, guest, loading, login, logout, setGuest, setUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);
