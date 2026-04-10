import "./globals.css";

export const metadata = {
  title: "NVMe Health Core",
  description: "Enterprise NVMe predictive maintenance dashboard"
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body suppressHydrationWarning>{children}</body>
    </html>
  );
}
