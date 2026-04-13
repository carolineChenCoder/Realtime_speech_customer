export interface HotelSummary {
  code: string;
  name: string;
  timezone: string;
  default_language: string;
}

export interface AuthUser {
  id: string;
  email: string;
  display_name: string;
  roles: string[];
  permissions: string[];
  is_superuser: boolean;
}

export interface SessionPayload {
  user: AuthUser;
  hotels: HotelSummary[];
  current_hotel: HotelSummary;
}

export interface LoginResponse extends SessionPayload {
  access_token: string;
  token_type: string;
}
