import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { ArrowRight, Sparkles } from "lucide-react";

export const CTASection = () => {
  const navigate = useNavigate();

  return (
    <section className="py-24 px-4 relative">
      <div className="max-w-4xl mx-auto">
        <div className="relative p-12 rounded-3xl bg-gradient-to-br from-primary/20 via-primary-glow/10 to-accent/20 backdrop-blur-md border border-primary/30 overflow-hidden animate-fade-in">
          {/* Animated background elements */}
          <div className="absolute top-0 right-0 w-64 h-64 bg-primary/20 rounded-full blur-3xl animate-pulse" />
          <div className="absolute bottom-0 left-0 w-64 h-64 bg-accent/20 rounded-full blur-3xl animate-pulse" style={{ animationDelay: '1s' }} />
          
          <div className="relative text-center space-y-6">
            <h2 className="text-4xl md:text-5xl font-bold bg-gradient-to-r from-primary via-primary-glow to-accent bg-clip-text text-transparent">
              Stop Fraud Before It Costs You Billions
            </h2>
            <p className="text-xl text-muted-foreground max-w-2xl mx-auto">
              Join the revolution in insurance fraud detection. Protect your business with AI-powered detection and blockchain-verified transparency.
            </p>
            <div className="flex flex-col sm:flex-row gap-4 justify-center pt-6">
              <Button 
                size="lg" 
                onClick={() => navigate("/register")}
                className="group relative overflow-hidden bg-gradient-to-r from-primary via-primary-glow to-primary hover:shadow-2xl hover:shadow-primary/40 transition-all duration-500 text-lg px-10 py-7 h-auto hover:scale-105"
              >
                <span className="relative z-10 flex items-center font-semibold">
                  Start Free Trial
                  <ArrowRight className="ml-2 h-5 w-5 group-hover:translate-x-1 transition-transform" />
                </span>
                <div className="absolute inset-0 bg-gradient-to-r from-primary-glow via-accent to-primary opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              </Button>
              <Button 
                size="lg" 
                variant="outline"
                onClick={() => navigate("/login")}
                className="group border-2 border-primary/30 hover:border-primary bg-card/50 backdrop-blur-sm hover:bg-primary/10 text-lg px-10 py-7 h-auto hover:scale-105 transition-all duration-300"
              >
                <span className="flex items-center font-semibold">
                  <Sparkles className="mr-2 h-5 w-5 group-hover:rotate-12 transition-transform duration-300" />
                  Sign In
                </span>
              </Button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
