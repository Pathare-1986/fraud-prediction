import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogFooter } from "@/components/ui/dialog";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { LogOut, CheckCircle, XCircle, Clock, TrendingUp, Shield, Users, DollarSign, Activity, FileText } from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, PieChart, Pie, Cell } from "recharts";

interface Claim {
  id: string;
  user_id: string;
  policy_number: string;
  claim_type: string;
  description: string;
  claim_amount: number;
  status: string;
  created_at: string;
  document_url: string | null;
  tabular_score?: number;
  image_score?: number;
  hybrid_score?: number;
  risk_level?: string;
  prediction?: number;
  profiles?: {
    full_name: string;
    email: string;
  };
  is_verified?: boolean;
  blockchain_hash?: string;
  blockchain_tx_id?: string;
}

const COLORS = {
  Pending: "#F59E0B",
  Approved: "#10B981",
  Rejected: "#EF4444"
};

const AdminDashboard = () => {
  const navigate = useNavigate();
  const [claims, setClaims] = useState<Claim[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<string>("all");
  const [selectedClaim, setSelectedClaim] = useState<Claim | null>(null);
  const [verificationResult, setVerificationResult] = useState<{ isValid: boolean, status: string, checked: boolean } | null>(null);
  const [verifying, setVerifying] = useState<boolean>(false);

  useEffect(() => {
    checkAdminAuth();
    loadClaims();
  }, []);

  const checkAdminAuth = async () => {
    const token = localStorage.getItem("jwt");
    if (!token) {
      toast.error("Not authenticated");
      navigate("/login");
      return;
    }
    // verify token by calling /me
    try {
      const meRes = await fetch("http://localhost:8000/api/auth/me", { headers: { Authorization: `Bearer ${token}` } });
      if (!meRes.ok) throw new Error("Not authorized");
      const user = await meRes.json();
      if (user.role !== "admin") {
        toast.error("Admin access required");
        navigate("/login");
        return;
      }
      toast.success("Admin authenticated successfully!");
    } catch (e) {
      toast.error("Admin auth failed");
      navigate("/login");
    }
  };

  const loadClaims = async () => {
    try {
      const token = localStorage.getItem("jwt");
      if (!token) {
        toast.error("Not authenticated");
        navigate("/login");
        return;
      }
      const res = await fetch("http://localhost:8000/api/admin/claims", { headers: { Authorization: `Bearer ${token}` } });
      if (!res.ok) throw new Error("Failed to load claims");
      const json = await res.json();
      setClaims(json || []);
    } catch (error: any) {
      toast.error("Error loading claims");
    } finally {
      setLoading(false);
    }
  };

  const handleStatusUpdate = async (claimId: string, newStatus: "Pending" | "Approved" | "Rejected") => {
    try {
      const token = localStorage.getItem("jwt");
      await fetch(`http://localhost:8000/api/admin/update-claim/${claimId}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${token}`
        },
        body: JSON.stringify({ status: newStatus })
      });
      toast.success(`Claim ${newStatus.toLowerCase()} successfully`);
      loadClaims();
    } catch (error: any) {
      toast.error("Error updating claim status");
    }
  };

  const handleVerifyIntegrity = async (claimId: string) => {
    setVerifying(true);
    try {
      const token = localStorage.getItem("jwt");
      const res = await fetch(`http://localhost:8000/api/admin/verify-claim/${claimId}`, {
        headers: { Authorization: `Bearer ${token}` }
      });
      if (!res.ok) throw new Error("Failed to verify claim");
      const json = await res.json();
      setVerificationResult({ isValid: json.is_valid, status: json.tamper_status, checked: true });
      if (json.is_valid) {
        toast.success("Blockchain verification successful: Claim is intact.");
      } else {
        toast.error("Tampering detected in claim data!");
      }
    } catch (error: any) {
      toast.error("Error verifying claim against blockchain");
    } finally {
      setVerifying(false);
    }
  };

  const handleViewDocument = async (value: string | null) => {
    if (!value) return;
    try {
      // If it's already a full URL, open it directly
      if (/^https?:\/\//i.test(value)) {
        window.open(value, '_blank');
        return;
      }

      // Placeholder logic for document viewing
      toast.success("Document view logic not implemented");
    } catch (e) {
      toast.error('Unable to open document');
    }
  };

  const handleLogout = async () => {
    localStorage.removeItem("jwt");
    toast.success("Logged out successfully!");
    navigate("/login");
  };

  const getStats = () => {
    const total = claims.length;
    const pending = claims.filter(c => c.status === "Pending").length;
    const approved = claims.filter(c => c.status === "Approved").length;
    const rejected = claims.filter(c => c.status === "Rejected").length;
    const totalAmount = claims.reduce((sum, c) => sum + (Number(c.claim_amount) || 0), 0);
    const approvedAmount = claims
      .filter(c => c.status === "Approved")
      .reduce((sum, c) => sum + (Number(c.claim_amount) || 0), 0);

    return { total, pending, approved, rejected, totalAmount, approvedAmount };
  };

  const getChartData = () => {
    const statusData = [
      { name: "Pending", value: claims.filter(c => c.status === "Pending").length, fill: COLORS.Pending },
      { name: "Approved", value: claims.filter(c => c.status === "Approved").length, fill: COLORS.Approved },
      { name: "Rejected", value: claims.filter(c => c.status === "Rejected").length, fill: COLORS.Rejected }
    ];

    const typeCounts: Record<string, number> = {};
    claims.forEach(c => {
      let type = c.claim_type || "General";
      // Group by the base type if it contains a hyphen, for cleaner UI
      if (type.includes(" - ")) {
        type = type.split(" - ")[0];
      }
      typeCounts[type] = (typeCounts[type] || 0) + 1;
    });

    let typeData = Object.entries(typeCounts)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 5);

    if (typeData.length === 0) {
      typeData = [{ name: "No Data", count: 0 }];
    }

    return { statusData, typeData };
  };

  const filteredClaims = filter === "all" ? claims : claims.filter(c => c.status === filter);
  const stats = getStats();
  const chartData = getChartData();

  const getDisplayName = (p?: { full_name: string; email: string } | undefined) => {
    if (!p) return "User";
    if (p.full_name && p.full_name.trim().length > 0) return p.full_name;
    if (p.email && p.email.includes("@")) return p.email.split("@")[0];
    return "User";
  };

  const getInitial = (p?: { full_name: string; email: string } | undefined) => {
    const name = getDisplayName(p);
    return name.charAt(0).toUpperCase() || "U";
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-background">
        <p className="text-lg text-muted-foreground">Loading...</p>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-background via-background to-primary/5">
      {/* Header */}
      <header className="border-b bg-card/80 backdrop-blur-sm sticky top-0 z-10 shadow-sm">
        <div className="container mx-auto px-4 py-4">
          <div className="flex justify-between items-center">
            <div className="flex items-center gap-3">
              <div className="w-12 h-12 rounded-full bg-gradient-to-br from-primary to-primary/60 flex items-center justify-center animate-scale-in">
                <Shield className="w-6 h-6 text-primary-foreground" />
              </div>
              <div>
                <h1 className="text-2xl font-bold bg-gradient-to-r from-primary to-primary/60 bg-clip-text text-transparent">
                  Admin Dashboard
                </h1>
                <p className="text-sm text-muted-foreground">Manage all insurance claims</p>
              </div>
            </div>
            <Button variant="outline" onClick={handleLogout} className="hover-scale">
              <LogOut className="mr-2 h-4 w-4" />
              Logout
            </Button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        {/* Stats Cards */}
        <div className="grid md:grid-cols-4 gap-4 mb-8">
          <Card className="border-primary/20 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Total Claims</CardDescription>
                <Activity className="w-5 h-5 text-primary" />
              </div>
              <CardTitle className="text-4xl font-bold bg-gradient-to-br from-primary to-primary/60 bg-clip-text text-transparent">
                {stats.total}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card className="border-warning/30 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.1s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Pending Review</CardDescription>
                <Clock className="w-5 h-5 text-warning" />
              </div>
              <CardTitle className="text-4xl font-bold text-warning">{stats.pending}</CardTitle>
            </CardHeader>
          </Card>
          <Card className="border-success/30 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.2s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Approved</CardDescription>
                <CheckCircle className="w-5 h-5 text-success" />
              </div>
              <CardTitle className="text-4xl font-bold text-success">{stats.approved}</CardTitle>
            </CardHeader>
          </Card>
          <Card className="border-destructive/30 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.3s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Rejected</CardDescription>
                <XCircle className="w-5 h-5 text-destructive" />
              </div>
              <CardTitle className="text-4xl font-bold text-destructive">{stats.rejected}</CardTitle>
            </CardHeader>
          </Card>
        </div>

        {/* Analytics Charts */}
        <div className="grid md:grid-cols-2 gap-6 mb-8">
          <Card className="border-primary/10 shadow-lg hover-scale transition-all animate-fade-in">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <TrendingUp className="w-5 h-5 text-primary" />
                Claims by Status
              </CardTitle>
              <CardDescription>Distribution of claim statuses</CardDescription>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={250}>
                <PieChart>
                  <Pie
                    data={chartData.statusData}
                    cx="50%"
                    cy="50%"
                    labelLine={false}
                    label={(entry) => `${entry.name}: ${entry.value}`}
                    outerRadius={80}
                    fill="#8884d8"
                    dataKey="value"
                  >
                    {chartData.statusData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.fill} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <Card className="border-primary/10 shadow-lg hover-scale transition-all animate-fade-in" style={{ animationDelay: "0.1s" }}>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Activity className="w-5 h-5 text-primary" />
                Claims by Type
              </CardTitle>
              <CardDescription>Breakdown by claim categories</CardDescription>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={250}>
                <BarChart data={chartData.typeData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" />
                  <YAxis stroke="hsl(var(--muted-foreground))" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "hsl(var(--card))",
                      border: "1px solid hsl(var(--border))",
                      borderRadius: "8px"
                    }}
                  />
                  <Bar dataKey="count" fill="hsl(var(--primary))" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </div>

        {/* Financial Summary */}
        <div className="grid md:grid-cols-2 gap-4 mb-8">
          <Card className="border-primary/20 hover-scale transition-all hover:shadow-lg animate-fade-in">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Total Claimed Amount</CardDescription>
                <DollarSign className="w-5 h-5 text-primary" />
              </div>
              <CardTitle className="text-3xl font-bold">${stats.totalAmount.toFixed(2)}</CardTitle>
              <p className="text-sm text-muted-foreground mt-2">Across all claims</p>
            </CardHeader>
          </Card>
          <Card className="border-success/20 hover-scale transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.1s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Approved Amount</CardDescription>
                <TrendingUp className="w-5 h-5 text-success" />
              </div>
              <CardTitle className="text-3xl font-bold text-success">${stats.approvedAmount.toFixed(2)}</CardTitle>
              <p className="text-sm text-muted-foreground mt-2">
                {stats.approved > 0 ? `${((stats.approvedAmount / stats.totalAmount) * 100).toFixed(1)}% of total` : "No approved claims yet"}
              </p>
            </CardHeader>
          </Card>
        </div>

        {/* Filter Buttons */}
        <div className="flex flex-wrap gap-2 mb-6 animate-fade-in">
          <Button
            variant={filter === "all" ? "default" : "outline"}
            onClick={() => setFilter("all")}
            className={filter === "all" ? "bg-gradient-to-r from-primary to-primary/80" : "hover-scale"}
          >
            <Activity className="w-4 h-4 mr-2" />
            All Claims
          </Button>
          <Button
            variant={filter === "Pending" ? "default" : "outline"}
            onClick={() => setFilter("Pending")}
            className={filter === "Pending" ? "bg-warning text-warning-foreground" : "hover-scale"}
          >
            <Clock className="w-4 h-4 mr-2" />
            Pending
          </Button>
          <Button
            variant={filter === "Approved" ? "default" : "outline"}
            onClick={() => setFilter("Approved")}
            className={filter === "Approved" ? "bg-success text-success-foreground" : "hover-scale"}
          >
            <CheckCircle className="w-4 h-4 mr-2" />
            Approved
          </Button>
          <Button
            variant={filter === "Rejected" ? "default" : "outline"}
            onClick={() => setFilter("Rejected")}
            className={filter === "Rejected" ? "bg-destructive text-destructive-foreground" : "hover-scale"}
          >
            <XCircle className="w-4 h-4 mr-2" />
            Rejected
          </Button>
        </div>

        {/* Claims Table */}
        <Card className="shadow-lg border-primary/10 animate-fade-in">
          <CardHeader>
            <div className="flex items-center justify-between">
              <div>
                <CardTitle className="flex items-center gap-2">
                  <Users className="w-5 h-5 text-primary" />
                  All Claims
                </CardTitle>
                <p className="text-sm text-muted-foreground mt-1">
                  Showing {filteredClaims.length} of {claims.length} total claims
                </p>
              </div>
            </div>
          </CardHeader>
          <CardContent className="p-0">
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead className="border-b bg-gradient-to-r from-primary/10 to-primary/5">
                  <tr>
                    <th className="text-left p-4 font-semibold">User</th>
                    <th className="text-left p-4 font-semibold">Policy #</th>
                    <th className="text-left p-4 font-semibold">Type</th>
                    <th className="text-left p-4 font-semibold">AI Risk Score</th>
                    <th className="text-left p-4 font-semibold">Status</th>
                    <th className="text-left p-4 font-semibold">Document</th>
                    <th className="text-left p-4 font-semibold">Date</th>
                    <th className="text-left p-4 font-semibold">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredClaims.map((claim, index) => (
                    <tr
                      key={claim.id}
                      className="border-b hover:bg-primary/5 cursor-pointer transition-all duration-200 animate-fade-in"
                      style={{ animationDelay: `${index * 0.05}s` }}
                      onClick={() => setSelectedClaim(claim)}
                    >
                      <td className="p-4">
                        <div className="flex items-center gap-3">
                          <div className="w-10 h-10 rounded-full bg-gradient-to-br from-primary/30 to-primary/10 flex items-center justify-center text-primary font-semibold">
                            {getInitial(claim.profiles)}
                          </div>
                          <div>
                            <p className="font-medium">{getDisplayName(claim.profiles)}</p>
                            <p className="text-xs text-muted-foreground">{claim.profiles?.email || ""}</p>
                          </div>
                        </div>
                      </td>
                      <td className="p-4 font-medium text-primary">
                        {claim.policy_number === "0" || !claim.policy_number ? `POL-${claim.id.slice(-6).toUpperCase()}` : claim.policy_number}
                      </td>
                      <td className="p-4">
                        <Badge variant="outline" className="font-normal">
                          {claim.claim_type}
                        </Badge>
                      </td>
                      <td className="p-4">
                        <div className="flex flex-col gap-1 min-w-[100px]">
                          <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className={`h-full transition-all duration-1000 ${(claim.hybrid_score || 0) > 0.6 ? 'bg-red-500' :
                                (claim.hybrid_score || 0) > 0.3 ? 'bg-amber-500' : 'bg-emerald-500'
                                }`}
                              style={{ width: `${(claim.hybrid_score || 0) * 100}%` }}
                            />
                          </div>
                          <div className="flex justify-between items-center">
                            <span className="text-[10px] font-black uppercase text-slate-500 tracking-tighter">
                              {(claim.hybrid_score || 0) > 0.6 ? 'High Risk' : (claim.hybrid_score || 0) > 0.3 ? 'Moderate' : 'Low Risk'}
                            </span>
                            <span className="text-[10px] font-mono font-bold">
                              {((claim.hybrid_score || 0) * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      </td>
                      <td className="p-4">
                        <Badge
                          variant={
                            claim.status === "Approved" ? "default" :
                              claim.status === "Rejected" ? "destructive" : "secondary"
                          }
                          className="hover-scale"
                        >
                          {claim.status}
                        </Badge>
                      </td>
                      <td className="p-4">
                        {claim.document_url ? (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => handleViewDocument(claim.document_url)}
                            className="gap-2 hover-scale"
                            title="View Document"
                          >
                            <FileText className="h-4 w-4" />
                            View
                          </Button>
                        ) : (
                          <span className="text-xs text-muted-foreground italic">None</span>
                        )}
                      </td>
                      <td className="p-4 text-muted-foreground text-sm">
                        {new Date(claim.created_at).toLocaleDateString()}
                      </td>
                      <td className="p-4">
                        {claim.status === "Pending" && (
                          <div className="flex gap-2">
                            <Button
                              size="sm"
                              onClick={() => handleStatusUpdate(claim.id, "Approved")}
                              className="bg-success hover:bg-success/90 text-success-foreground hover-scale"
                            >
                              <CheckCircle className="h-4 w-4 mr-1" />
                              Approve
                            </Button>
                            <Button
                              size="sm"
                              variant="destructive"
                              onClick={() => handleStatusUpdate(claim.id, "Rejected")}
                              className="hover-scale"
                            >
                              <XCircle className="h-4 w-4 mr-1" />
                              Reject
                            </Button>
                          </div>
                        )}
                        {claim.status !== "Pending" && (
                          <span className="text-sm text-muted-foreground italic">Processed</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
        {/* Claim Details Modal */}
        {selectedClaim && (
          <Dialog open={!!selectedClaim} onOpenChange={() => { setSelectedClaim(null); setVerificationResult(null); }}>
            <DialogContent className="max-w-4xl max-h-[90vh] overflow-y-auto bg-white">
              <DialogHeader>
                <DialogTitle className="text-2xl font-bold flex items-center gap-2">
                  <Shield className="text-primary" /> Claim Review: {selectedClaim.policy_number || "N/A"}
                </DialogTitle>
                <DialogDescription>
                  Reviewing submission from {getDisplayName(selectedClaim.profiles)}
                </DialogDescription>
              </DialogHeader>
              <div className="grid md:grid-cols-2 gap-6 py-4">
                <div className="space-y-4">
                  <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1">Claimant & Policy</h3>
                  <div className="grid grid-cols-2 gap-2 text-sm">
                    <span className="text-muted-foreground">User:</span>
                    <span className="font-medium">{getDisplayName(selectedClaim.profiles)}</span>
                    <span className="text-muted-foreground">Email:</span>
                    <span className="font-medium truncate">{selectedClaim.profiles?.email}</span>
                    <span className="text-muted-foreground">Amount:</span>
                    <span className="font-bold">${(Number(selectedClaim.claim_amount) || 0).toFixed(2)}</span>
                    <span className="text-muted-foreground">Type:</span>
                    <span>{selectedClaim.claim_type || "General"}</span>
                  </div>

                  <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1 mt-6">AI Fraud Scores</h3>
                  <div className="space-y-3">
                    <div className="p-4 bg-primary/5 rounded-lg border border-primary/10">
                      <div className="flex justify-between items-center mb-2">
                        <span className="text-xs font-bold uppercase">Multimodal Hybrid Score</span>
                        <Badge variant={(selectedClaim.hybrid_score || 0) > 0.6 ? 'destructive' : 'default'}>
                          {selectedClaim.risk_level || "Low"} Risk
                        </Badge>
                      </div>
                      <div className="text-3xl font-black text-primary">
                        {((selectedClaim.hybrid_score || 0) * 100).toFixed(1)}%
                      </div>
                      <div className="grid grid-cols-2 gap-2 mt-4">
                        <div className="p-2 bg-white rounded border">
                          <div className="text-[10px] text-muted-foreground">Tabular (XGB)</div>
                          <div className="font-bold">{((selectedClaim.tabular_score || 0) * 100).toFixed(1)}%</div>
                        </div>
                        <div className="p-2 bg-white rounded border">
                          <div className="text-[10px] text-muted-foreground">Vision (CNN)</div>
                          <div className="font-bold">{((selectedClaim.image_score || 0) * 100).toFixed(1)}%</div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="space-y-4">
                  <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1">Raw Evidence Data</h3>
                  <div className="bg-slate-50 p-4 rounded-lg text-sm space-y-2 max-h-[300px] overflow-y-auto">
                    {Object.entries(selectedClaim).map(([key, value]) => {
                      if (["id", "_id", "profiles", "created_at", "createdAt", "document_url", "tabular_score", "image_score", "hybrid_score", "risk_level", "prediction", "user_email"].includes(key)) return null;
                      return (
                        <div key={key} className="flex justify-between border-b border-gray-100 pb-1 py-1">
                          <span className="text-gray-500 capitalize">{key.replace(/([A-Z])/g, ' $1')}:</span>
                          <span className="font-medium text-right ml-2">{String(value)}</span>
                        </div>
                      );
                    })}
                  </div>
                  {selectedClaim.document_url && (
                    <Button
                      className="w-full gap-2"
                      variant="outline"
                      onClick={() => handleViewDocument(selectedClaim.document_url)}
                    >
                      <FileText className="w-4 h-4" /> View Full Damage Image
                    </Button>
                  )}

                  <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1 mt-6">Blockchain Integrity</h3>
                  <div className="bg-slate-50 p-4 rounded-lg border border-slate-200">
                    <div className="flex justify-between items-center mb-4">
                      <span className="text-sm font-medium">Verify data against Ledger</span>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => handleVerifyIntegrity(selectedClaim.id)}
                        disabled={verifying}
                      >
                        {verifying ? "Verifying..." : "Verify Integrity"}
                      </Button>
                    </div>
                    {verificationResult?.checked && (
                      <div className={`p-3 rounded flex items-center gap-2 ${verificationResult.isValid ? "bg-success/10 text-success border border-success/20" : "bg-destructive/10 text-destructive border border-destructive/20"}`}>
                        {verificationResult.isValid ? <CheckCircle className="w-5 h-5" /> : <XCircle className="w-5 h-5" />}
                        <span className="font-bold text-sm">
                          {verificationResult.isValid ? "Verified by Blockchain (Intact)" : "Tampering Detected!"}
                        </span>
                      </div>
                    )}
                    {selectedClaim.blockchain_tx_id && (
                      <div className="mt-2 text-[10px] text-muted-foreground truncate" title={selectedClaim.blockchain_tx_id}>
                        Tx ID: {selectedClaim.blockchain_tx_id}
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-4 bg-slate-50 p-4 rounded-xl mt-4 border border-slate-200">
                <div className="flex-1">
                  <p className="text-sm font-bold">Action Required</p>
                  <p className="text-xs text-muted-foreground">Select a final status for this claim.</p>
                </div>
                {selectedClaim.status === "Pending" ? (
                  <div className="flex gap-2">
                    <Button
                      onClick={() => { handleStatusUpdate(selectedClaim.id, "Approved"); setSelectedClaim(null); }}
                      className="bg-success hover:bg-success/90 text-success-foreground"
                    >
                      <CheckCircle className="h-4 w-4 mr-1" /> Approve
                    </Button>
                    <Button
                      variant="destructive"
                      onClick={() => { handleStatusUpdate(selectedClaim.id, "Rejected"); setSelectedClaim(null); }}
                    >
                      <XCircle className="h-4 w-4 mr-1" /> Reject
                    </Button>
                  </div>
                ) : (
                  <Badge variant="outline" className="text-lg py-1 px-4">{selectedClaim.status}</Badge>
                )}
              </div>
              <DialogFooter>
                <Button variant="ghost" onClick={() => setSelectedClaim(null)}>Close</Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        )}
      </main>
    </div>
  );
};

export default AdminDashboard;