import { TrendingUp, Shield, DollarSign, AlertTriangle } from "lucide-react";

const stats = [
  { icon: DollarSign, value: "$40B+", label: "Annual Fraud Losses" },
  { icon: Shield, value: "95%+", label: "Detection Accuracy" },
  { icon: TrendingUp, value: "50K+", label: "Claims Analyzed" },
  { icon: AlertTriangle, value: "<30s", label: "Fraud Detection Time" },
];

export const StatsSection = () => {
  return (
    <section className="py-24 px-4 relative">
      <div className="max-w-7xl mx-auto">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
          {stats.map((stat, index) => (
            <div
              key={index}
              className="group relative p-8 rounded-2xl bg-gradient-to-br from-card/60 via-card/40 to-card/20 backdrop-blur-md border border-border/50 hover:border-primary/50 transition-all duration-500 hover:shadow-2xl hover:shadow-primary/20 animate-fade-in hover:-translate-y-2"
              style={{ animationDelay: `${index * 0.1}s` }}
            >
              <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-primary/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              <div className="relative text-center">
                <div className="mb-4 inline-block p-4 rounded-xl bg-gradient-to-br from-primary/20 to-primary-glow/10 group-hover:scale-110 transition-transform duration-300">
                  <stat.icon className="w-8 h-8 text-primary" />
                </div>
                <div className="text-4xl font-bold bg-gradient-to-r from-primary to-primary-glow bg-clip-text text-transparent mb-2">
                  {stat.value}
                </div>
                <div className="text-muted-foreground">{stat.label}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
