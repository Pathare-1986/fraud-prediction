import { useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Shield, Lock, Sparkles, TrendingUp, Brain, Eye, FileCheck, CheckCircle, AlertTriangle } from "lucide-react";
import { Hero3D } from "@/components/Hero3D";
import { StatsSection } from "@/components/StatsSection";
import { HowItWorks } from "@/components/HowItWorks";
import { Testimonials } from "@/components/Testimonials";
import { CTASection } from "@/components/CTASection";
import { Footer } from "@/components/Footer";

const Home = () => {
  const navigate = useNavigate();

  useEffect(() => {
    // Removed Supabase auth logic
  }, [navigate]);

  return (
    <div className="min-h-screen relative overflow-hidden bg-background">
      {/* Enhanced Animated background with 3D and grid */}
      <Hero3D />
      <div className="absolute inset-0 bg-gradient-to-br from-primary/5 via-background to-accent/5" />
      <div className="absolute inset-0 bg-[linear-gradient(to_right,hsl(var(--border))_1px,transparent_1px),linear-gradient(to_bottom,hsl(var(--border))_1px,transparent_1px)] bg-[size:4rem_4rem] [mask-image:radial-gradient(ellipse_80%_50%_at_50%_0%,#000_70%,transparent_110%)] opacity-20" />
      <div className="absolute top-20 -right-20 w-[500px] h-[500px] bg-primary/20 rounded-full blur-3xl animate-pulse" />
      <div className="absolute bottom-20 -left-20 w-[600px] h-[600px] bg-accent/20 rounded-full blur-3xl animate-pulse" style={{ animationDelay: '1s' }} />
      <div className="absolute top-1/2 left-1/3 w-[400px] h-[400px] bg-primary-glow/10 rounded-full blur-3xl animate-float" />
      <div className="absolute bottom-1/3 right-1/4 w-[300px] h-[300px] bg-accent/15 rounded-full blur-2xl animate-float" style={{ animationDelay: '2s' }} />
      
      {/* Content */}
      <div className="relative z-10 min-h-screen flex flex-col items-center justify-center p-4">
        <div className="text-center space-y-8 max-w-4xl">
          {/* Hero Icon */}
          <div className="flex justify-center mb-6 animate-scale-in">
            <div className="relative animate-float">
              <div className="absolute inset-0 bg-gradient-to-br from-primary via-primary-glow to-accent opacity-40 blur-2xl rounded-full animate-glow scale-150" />
              <div className="absolute -inset-1 bg-gradient-to-br from-primary to-accent opacity-30 blur-xl rounded-2xl" />
              <div className="relative p-8 bg-gradient-to-br from-primary via-primary-glow to-accent rounded-3xl shadow-2xl border border-primary-foreground/10">
                <Shield className="w-24 h-24 text-primary-foreground drop-shadow-2xl" strokeWidth={1.5} />
              </div>
            </div>
          </div>
          
          {/* Main Heading */}
          <h1 className="text-6xl md:text-8xl font-bold bg-gradient-to-r from-primary via-primary-glow to-accent bg-clip-text text-transparent animate-slide-up leading-tight tracking-tight">
            Block Fraud AI
            <span className="block mt-2 text-4xl md:text-6xl">Smart Insurance Claims</span>
          </h1>
          
          {/* Subtitle */}
          <p className="text-xl md:text-2xl text-muted-foreground/80 max-w-2xl mx-auto animate-fade-in leading-relaxed" style={{ animationDelay: '0.2s' }}>
            Advanced fraud detection and claims management system.
            <span className="block mt-2 text-lg md:text-xl">Submit, track, and manage your insurance claims securely.</span>
          </p>
          
          {/* CTA Buttons */}
          <div className="flex flex-col sm:flex-row gap-6 justify-center pt-12 animate-fade-in" style={{ animationDelay: '0.4s' }}>
            <Button 
              size="lg" 
              onClick={() => navigate("/login")}
              className="group relative overflow-hidden bg-gradient-to-r from-primary via-primary-glow to-primary hover:shadow-2xl hover:shadow-primary/40 transition-all duration-500 text-lg px-10 py-7 h-auto hover:scale-105"
            >
              <span className="relative z-10 flex items-center font-semibold">
                <Lock className="mr-3 h-6 w-6" />
                Login to Dashboard
              </span>
              <div className="absolute inset-0 bg-gradient-to-r from-primary-glow via-accent to-primary opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              <div className="absolute inset-0 opacity-0 group-hover:opacity-100 transition-opacity duration-500">
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/20 to-transparent translate-x-[-200%] group-hover:translate-x-[200%] transition-transform duration-1000" />
              </div>
            </Button>
            <Button 
              size="lg" 
              variant="outline"
              onClick={() => navigate("/register")}
              className="group border-2 border-primary/30 hover:border-primary bg-card/50 backdrop-blur-sm hover:bg-primary/10 text-lg px-10 py-7 h-auto hover:scale-105 transition-all duration-300 hover:shadow-xl hover:shadow-primary/20"
            >
              <span className="flex items-center font-semibold">
                <Sparkles className="mr-3 h-6 w-6 group-hover:rotate-12 transition-transform duration-300" />
                Get Started Free
              </span>
            </Button>
          </div>
          
          {/* Features Grid */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8 pt-20 px-4">
            <div className="group relative p-8 rounded-2xl bg-gradient-to-br from-card/80 via-card/50 to-card/30 backdrop-blur-md border border-border/50 hover:border-primary/50 transition-all duration-500 hover:shadow-2xl hover:shadow-primary/20 animate-fade-in hover:-translate-y-3" style={{ animationDelay: '0.6s' }}>
              <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-primary/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              <div className="relative">
                <div className="mb-6 inline-block p-4 rounded-xl bg-gradient-to-br from-primary/20 to-primary-glow/10 group-hover:scale-110 group-hover:rotate-3 transition-all duration-300">
                  <Sparkles className="w-12 h-12 text-primary animate-bounce-slow" />
                </div>
                <h3 className="text-2xl font-bold mb-3 bg-gradient-to-r from-foreground to-foreground/70 bg-clip-text text-transparent">AI-Powered</h3>
                <p className="text-muted-foreground leading-relaxed">Intelligent fraud detection and automated claim processing</p>
              </div>
            </div>
            
            <div className="group relative p-8 rounded-2xl bg-gradient-to-br from-card/80 via-card/50 to-card/30 backdrop-blur-md border border-border/50 hover:border-accent/50 transition-all duration-500 hover:shadow-2xl hover:shadow-accent/20 animate-fade-in hover:-translate-y-3" style={{ animationDelay: '0.7s' }}>
              <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-accent/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              <div className="relative">
                <div className="mb-6 inline-block p-4 rounded-xl bg-gradient-to-br from-accent/20 to-accent/10 group-hover:scale-110 group-hover:-rotate-3 transition-all duration-300">
                  <Lock className="w-12 h-12 text-accent animate-bounce-slow" style={{ animationDelay: '0.5s' }} />
                </div>
                <h3 className="text-2xl font-bold mb-3 bg-gradient-to-r from-foreground to-foreground/70 bg-clip-text text-transparent">Secure Storage</h3>
                <p className="text-muted-foreground leading-relaxed">Protected claim records with enterprise-grade security and encryption</p>
              </div>
            </div>
            
            <div className="group relative p-8 rounded-2xl bg-gradient-to-br from-card/80 via-card/50 to-card/30 backdrop-blur-md border border-border/50 hover:border-primary/50 transition-all duration-500 hover:shadow-2xl hover:shadow-primary/20 animate-fade-in hover:-translate-y-3" style={{ animationDelay: '0.8s' }}>
              <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-primary/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              <div className="relative">
                <div className="mb-6 inline-block p-4 rounded-xl bg-gradient-to-br from-primary/20 to-primary-glow/10 group-hover:scale-110 group-hover:rotate-3 transition-all duration-300">
                  <TrendingUp className="w-12 h-12 text-primary animate-bounce-slow" style={{ animationDelay: '1s' }} />
                </div>
                <h3 className="text-2xl font-bold mb-3 bg-gradient-to-r from-foreground to-foreground/70 bg-clip-text text-transparent">Real-time Analytics</h3>
                <p className="text-muted-foreground leading-relaxed">Track and analyze claims with live dashboards and comprehensive insights</p>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Additional Sections */}
      <div className="relative z-10">
        <StatsSection />
        
        {/* Problem Statement Section */}
        <section className="py-24 px-4 relative bg-gradient-to-b from-background via-background/95 to-background">
          <div className="max-w-6xl mx-auto">
            <div className="text-center mb-16">
              <h2 className="text-4xl md:text-5xl font-bold mb-4 bg-gradient-to-r from-primary to-primary-glow bg-clip-text text-transparent">
                The $40 Billion Problem
              </h2>
              <p className="text-xl text-muted-foreground max-w-3xl mx-auto">
                Insurance fraud is one of the most critical challenges faced by the global insurance industry
              </p>
            </div>
            
            <div className="grid md:grid-cols-2 gap-8 mb-12">
              <Card className="group hover:shadow-2xl hover:shadow-primary/10 transition-all duration-500 border-border/50 hover:border-primary/50">
                <CardContent className="p-8">
                  <div className="flex items-start gap-4">
                    <div className="p-3 rounded-lg bg-destructive/10">
                      <AlertTriangle className="w-6 h-6 text-destructive" />
                    </div>
                    <div>
                      <h3 className="text-xl font-semibold mb-2">Financial Impact</h3>
                      <p className="text-muted-foreground">
                        Fraudulent claims cause losses exceeding $40 billion annually in the U.S. alone, 
                        increasing premium rates for genuine customers and creating a lack of trust.
                      </p>
                    </div>
                  </div>
                </CardContent>
              </Card>
              
              <Card className="group hover:shadow-2xl hover:shadow-primary/10 transition-all duration-500 border-border/50 hover:border-primary/50">
                <CardContent className="p-8">
                  <div className="flex items-start gap-4">
                    <div className="p-3 rounded-lg bg-primary/10">
                      <Brain className="w-6 h-6 text-primary" />
                    </div>
                    <div>
                      <h3 className="text-xl font-semibold mb-2">Technology Gap</h3>
                      <p className="text-muted-foreground">
                        Traditional systems rely on manual verification and rule-based checks, which are slow, 
                        error-prone, and unable to adapt to evolving fraud tactics.
                      </p>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </div>
            
            <Card className="bg-gradient-to-br from-primary/5 via-primary/10 to-transparent border-primary/20">
              <CardContent className="p-8 text-center">
                <h3 className="text-2xl font-bold mb-4">Our Solution</h3>
                <p className="text-lg text-muted-foreground max-w-4xl mx-auto">
                  A streamlined, secure, and efficient fraud detection system that provides 
                  <span className="text-primary font-semibold"> fast claim processing</span> and 
                  <span className="text-primary font-semibold"> reliable verification</span> for transparent insurance management.
                </p>
              </CardContent>
            </Card>
          </div>
        </section>

        {/* Key Features Section */}
        <section className="py-24 px-4 relative">
          <div className="max-w-7xl mx-auto">
            <div className="text-center mb-16">
              <h2 className="text-4xl md:text-5xl font-bold mb-4 bg-gradient-to-r from-primary to-primary-glow bg-clip-text text-transparent">
                Powerful Features
              </h2>
              <p className="text-xl text-muted-foreground">
                Streamlined insurance claims management at your fingertips
              </p>
            </div>
            
            <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-8">
              {[
                {
                  icon: FileCheck,
                  title: "Easy Submission",
                  description: "Submit your insurance claims quickly with our intuitive form"
                },
                {
                  icon: Eye,
                  title: "Track Progress",
                  description: "Monitor your claim status in real-time from your dashboard"
                },
                {
                  icon: CheckCircle,
                  title: "Fast Approvals",
                  description: "Get quick responses on your claims with automated processing"
                },
                {
                  icon: Lock,
                  title: "Secure Storage",
                  description: "Your data is protected with enterprise-grade security"
                },
                {
                  icon: Brain,
                  title: "Smart Analytics",
                  description: "Comprehensive insights and reporting for administrators"
                },
                {
                  icon: Shield,
                  title: "Verified Protection",
                  description: "Reliable claim verification and fraud prevention measures"
                }
              ].map((feature, index) => (
                <Card 
                  key={index}
                  className="group hover:shadow-2xl hover:shadow-primary/20 transition-all duration-500 border-border/50 hover:border-primary/50 hover:-translate-y-2"
                >
                  <CardContent className="p-8">
                    <div className="mb-4 inline-block p-4 rounded-xl bg-gradient-to-br from-primary/20 to-primary-glow/10 group-hover:scale-110 transition-transform duration-300">
                      <feature.icon className="w-8 h-8 text-primary" />
                    </div>
                    <h3 className="text-xl font-bold mb-2">{feature.title}</h3>
                    <p className="text-muted-foreground">{feature.description}</p>
                  </CardContent>
                </Card>
              ))}
            </div>
          </div>
        </section>
        
        <HowItWorks />
        <Testimonials />
        <CTASection />
        <Footer />
      </div>
    </div>
  );
};

export default Home;
