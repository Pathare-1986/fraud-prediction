import { Upload, Brain, Lock, CheckCircle } from "lucide-react";

const steps = [
  {
    icon: Upload,
    title: "Submit Claim Data",
    description: "Policyholder submits insurance claim with accident details, photos, and documentation through our secure portal",
  },
  {
    icon: Brain,
    title: "ML Fraud Detection",
    description: "Our machine learning model analyzes claim patterns, images, and historical data to predict fraud probability in real-time",
  },
  {
    icon: Lock,
    title: "Blockchain Storage",
    description: "Claim data is securely hashed and stored on blockchain, creating an immutable, tamper-proof record for complete transparency",
  },
  {
    icon: CheckCircle,
    title: "Admin Review & Decision",
    description: "Administrators review fraud scores and blockchain-verified data to approve or reject claims with full audit trail",
  },
];

export const HowItWorks = () => {
  return (
    <section className="py-24 px-4 relative">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-16 animate-fade-in">
          <h2 className="text-5xl md:text-6xl font-bold bg-gradient-to-r from-primary via-primary-glow to-accent bg-clip-text text-transparent mb-4">
            How It Works
          </h2>
          <p className="text-xl text-muted-foreground max-w-2xl mx-auto">
            From claim submission to blockchain-verified decision in 4 simple steps
          </p>
        </div>

        <div className="relative">
          {/* Connection Line */}
          <div className="hidden md:block absolute top-1/2 left-0 right-0 h-0.5 bg-gradient-to-r from-transparent via-primary/30 to-transparent -translate-y-1/2" />
          
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
            {steps.map((step, index) => (
              <div
                key={index}
                className="group relative animate-fade-in"
                style={{ animationDelay: `${index * 0.2}s` }}
              >
                <div className="relative p-8 rounded-2xl bg-gradient-to-br from-card/80 via-card/50 to-card/30 backdrop-blur-md border border-border/50 hover:border-primary/50 transition-all duration-500 hover:shadow-2xl hover:shadow-primary/20 hover:-translate-y-3">
                  <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-primary/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
                  
                  <div className="relative">
                    {/* Step Number */}
                    <div className="absolute -top-12 -left-4 w-16 h-16 rounded-full bg-gradient-to-br from-primary via-primary-glow to-accent flex items-center justify-center text-2xl font-bold text-primary-foreground shadow-lg">
                      {index + 1}
                    </div>
                    
                    {/* Icon */}
                    <div className="mb-6 inline-block p-5 rounded-xl bg-gradient-to-br from-primary/20 to-primary-glow/10 group-hover:scale-110 group-hover:rotate-3 transition-all duration-300">
                      <step.icon className="w-12 h-12 text-primary" />
                    </div>
                    
                    {/* Content */}
                    <h3 className="text-2xl font-bold mb-3">{step.title}</h3>
                    <p className="text-muted-foreground leading-relaxed">
                      {step.description}
                    </p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};
