import type { Metadata } from "next";
// Use system fonts in offline/restricted builds to avoid Google Fonts fetch
import { AuthProvider } from "@/contexts/AuthContext";
import { ReviewModeProvider } from "@/contexts/ReviewModeContext";
import { ToastProvider } from "@/contexts/ToastContext";
import "./globals.css";

// If you want to re-enable Google fonts, import from next/font/google above and
// restore the variable classes here.
const geistSans = { variable: "" } as { variable: string };
const geistMono = { variable: "" } as { variable: string };

export const metadata: Metadata = {
  title: "DatasetHub",
  description: "Dataset visualization and management tool",
  icons: {
    icon: "/dataset-icon.png",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased`}
      >
        <AuthProvider>
          <ReviewModeProvider>
            <ToastProvider>
              {children}
            </ToastProvider>
          </ReviewModeProvider>
        </AuthProvider>
      </body>
    </html>
  );
}
