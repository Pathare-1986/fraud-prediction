import { Star } from "lucide-react";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";

const testimonials = [
  {
    name: "Sarah Johnson",
    role: "Claims Manager, AutoSecure Insurance",
    content: "BlockFraud AI has revolutionized our fraud detection process. We've reduced false claims by 85% and processing time from days to minutes. The blockchain integration gives us complete transparency.",
    rating: 5,
  },
  {
    name: "Michael Chen",
    role: "Risk Assessment Director",
    content: "The AI fraud probability scoring is incredibly accurate. It catches patterns we would have never spotted manually. Our claim approval confidence has increased dramatically.",
    rating: 5,
  },
  {
    name: "Emma Williams",
    role: "Insurance Operations Head",
    content: "What impressed us most is the tamper-proof blockchain records. Every claim has an immutable audit trail. This solved our duplicate claim problem completely. Outstanding system!",
    rating: 5,
  },
];

export const Testimonials = () => {
  return (
    <section className="py-24 px-4 relative">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-16 animate-fade-in">
          <h2 className="text-5xl md:text-6xl font-bold bg-gradient-to-r from-primary via-primary-glow to-accent bg-clip-text text-transparent mb-4">
            Trusted by Industry Leaders
          </h2>
          <p className="text-xl text-muted-foreground max-w-2xl mx-auto">
            Insurance companies worldwide rely on our fraud detection technology
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {testimonials.map((testimonial, index) => (
            <div
              key={index}
              className="group relative p-8 rounded-2xl bg-gradient-to-br from-card/80 via-card/50 to-card/30 backdrop-blur-md border border-border/50 hover:border-accent/50 transition-all duration-500 hover:shadow-2xl hover:shadow-accent/20 animate-fade-in hover:-translate-y-3"
              style={{ animationDelay: `${index * 0.15}s` }}
            >
              <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-accent/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
              
              <div className="relative">
                {/* Stars */}
                <div className="flex gap-1 mb-4">
                  {[...Array(testimonial.rating)].map((_, i) => (
                    <Star key={i} className="w-5 h-5 fill-primary text-primary" />
                  ))}
                </div>
                
                {/* Content */}
                <p className="text-muted-foreground mb-6 leading-relaxed">
                  "{testimonial.content}"
                </p>
                
                {/* Author */}
                <div className="flex items-center gap-3">
                  <Avatar className="border-2 border-primary/20">
                    <AvatarFallback className="bg-gradient-to-br from-primary/20 to-primary-glow/10 text-primary font-semibold">
                      {testimonial.name.split(' ').map(n => n[0]).join('')}
                    </AvatarFallback>
                  </Avatar>
                  <div>
                    <div className="font-semibold">{testimonial.name}</div>
                    <div className="text-sm text-muted-foreground">{testimonial.role}</div>
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
