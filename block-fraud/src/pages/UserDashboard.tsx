import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogFooter } from "@/components/ui/dialog";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { LogOut, Plus, FileText, Clock, CheckCircle, XCircle, TrendingUp, DollarSign, Activity, User } from "lucide-react";
import ClaimSubmissionModal from "@/components/ClaimSubmissionModal";
import ClaimAnalysisResult from '../components/ClaimAnalysisResult';
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, BarChart, Bar, XAxis, YAxis, CartesianGrid } from "recharts";

interface Claim {
  id: string;
  policy_number: string;
  claim_type: string;
  description: string;
  claim_amount: number;
  status: string;
  created_at: string;
  document_url: string | null;
  hybrid_score?: number;
  risk_level?: string;
}

interface Profile {
  full_name: string;
  email: string;
}

const UserDashboard = () => {
  const navigate = useNavigate();
  const [claims, setClaims] = useState<Claim[]>([]);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [loading, setLoading] = useState(true);
  const [showClaimModal, setShowClaimModal] = useState(false);
  const [selectedClaim, setSelectedClaim] = useState<Claim | null>(null);
  const [analysisResult, setAnalysisResult] = useState<{
    tabularScore: number;
    imageScore: number;
    hybridScore: number;
    riskLevel: string;
    message: string;
  } | null>(null);

  useEffect(() => {
    loadUserData();
  }, []);

  const loadUserData = async () => {
    try {
      const token = localStorage.getItem("jwt");
      if (!token) {
        toast.error("Not authenticated");
        navigate("/login");
        return;
      }

      // fetch profile
      const meRes = await fetch("http://localhost:8000/api/auth/me", { headers: { Authorization: `Bearer ${token}` } });
      if (!meRes.ok) throw new Error("Failed to load user profile");
      const profileData = await meRes.json();
      setProfile(profileData as Profile);

      // fetch claims
      const claimsRes = await fetch("http://localhost:8000/api/user/dashboard-data", { headers: { Authorization: `Bearer ${token}` } });
      if (!claimsRes.ok) throw new Error("Failed to load claims");
      const claimsData = await claimsRes.json();
      setClaims(claimsData.claims || []);
    } catch (error: any) {
      toast.error(error.message || "Error loading dashboard data");
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = async () => {
    localStorage.removeItem("jwt");
    toast.success("Logged out successfully!");
    navigate("/login");
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case "Approved":
        return <CheckCircle className="w-4 h-4" />;
      case "Rejected":
        return <XCircle className="w-4 h-4" />;
      default:
        return <Clock className="w-4 h-4" />;
    }
  };

  const getStatusVariant = (status: string): "default" | "secondary" | "destructive" => {
    switch (status) {
      case "Approved":
        return "default";
      case "Rejected":
        return "destructive";
      default:
        return "secondary";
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

      let path = value;
      if (/^https?:\/\//i.test(value)) {
        try {
          const url = new URL(value);
          const parts = url.pathname.split("/");
          const bucketIndex = parts.findIndex((p) => p === "claim-documents");
          if (bucketIndex !== -1 && bucketIndex + 1 < parts.length) {
            path = parts.slice(bucketIndex + 1).join("/");
          }
        } catch (_) { }
      }

      toast.error('Unable to open document');
    } catch (e) {
      toast.error('Unable to open document');
    }
  };

  const handleAnalysis = async (formData) => {
    try {
      const response = await fetch('/api/analyze-claim', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(formData),
      });

      const result = await response.json();

      setAnalysisResult({
        tabularScore: result.tabular_score,
        imageScore: result.image_score,
        hybridScore: result.hybrid_score,
        riskLevel: result.risk_level,
        message: result.message,
      });
    } catch (error) {
      console.error('Error analyzing claim:', error);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-background">
        <p className="text-lg text-muted-foreground">Loading...</p>
      </div>
    );
  }

  const totalClaimAmount = claims.reduce((sum, c) => sum + (Number(c.claim_amount) || 0), 0);
  const approvedAmount = claims.filter(c => c.status === "Approved").reduce((sum, c) => sum + (Number(c.claim_amount) || 0), 0);

  return (
    <div className="min-h-screen bg-gradient-to-br from-background via-background to-primary/5">
      {/* Header with Profile */}
      <header className="border-b bg-card/80 backdrop-blur-sm sticky top-0 z-10 shadow-sm">
        <div className="container mx-auto px-4 py-4">
          <div className="flex justify-between items-center">
            <div className="flex items-center gap-4">
              <div className="w-12 h-12 rounded-full bg-gradient-to-br from-primary to-primary/60 flex items-center justify-center text-primary-foreground font-bold text-lg animate-scale-in">
                {profile?.full_name?.charAt(0) || "U"}
              </div>
              <div>
                <h1 className="text-2xl font-bold bg-gradient-to-r from-primary to-primary/60 bg-clip-text text-transparent">
                  My Dashboard
                </h1>
                <p className="text-sm text-muted-foreground">Welcome back, {profile?.full_name}</p>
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
        {/* Profile Card */}
        <Card className="mb-8 border-primary/20 shadow-lg animate-fade-in">
          <CardContent className="p-6">
            <div className="flex items-center gap-6">
              <div className="w-20 h-20 rounded-full bg-gradient-to-br from-primary via-primary/80 to-primary/60 flex items-center justify-center text-primary-foreground font-bold text-3xl shadow-lg">
                {profile?.full_name?.charAt(0) || "U"}
              </div>
              <div className="flex-1">
                <h2 className="text-2xl font-bold mb-1">{profile?.full_name}</h2>
                <p className="text-muted-foreground flex items-center gap-2">
                  <User className="w-4 h-4" />
                  {profile?.email}
                </p>
              </div>
              <div className="text-right">
                <p className="text-sm text-muted-foreground mb-1">Member Status</p>
                <Badge className="bg-gradient-to-r from-primary to-primary/80 text-primary-foreground">
                  Active Member
                </Badge>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Stats Cards */}
        <div className="grid md:grid-cols-4 gap-4 mb-8">
          <Card className="border-primary/20 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Total Claims</CardDescription>
                <FileText className="w-5 h-5 text-primary" />
              </div>
              <CardTitle className="text-4xl font-bold bg-gradient-to-br from-primary to-primary/60 bg-clip-text text-transparent">
                {claims.length}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card className="border-warning/30 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.1s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Pending</CardDescription>
                <Clock className="w-5 h-5 text-warning" />
              </div>
              <CardTitle className="text-4xl font-bold text-warning">
                {claims.filter(c => c.status === "Pending").length}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card className="border-success/30 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.2s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Approved</CardDescription>
                <CheckCircle className="w-5 h-5 text-success" />
              </div>
              <CardTitle className="text-4xl font-bold text-success">
                {claims.filter(c => c.status === "Approved").length}
              </CardTitle>
            </CardHeader>
          </Card>
          <Card className="border-destructive/30 hover-scale cursor-pointer transition-all hover:shadow-lg animate-fade-in" style={{ animationDelay: "0.3s" }}>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Rejected</CardDescription>
                <XCircle className="w-5 h-5 text-destructive" />
              </div>
              <CardTitle className="text-4xl font-bold text-destructive">
                {claims.filter(c => c.status === "Rejected").length}
              </CardTitle>
            </CardHeader>
          </Card>
        </div>

        {/* Financial Overview & Analytics */}
        <div className="grid md:grid-cols-3 gap-4 mb-8">
          <Card className="border-primary/20 hover-scale transition-all hover:shadow-lg animate-fade-in md:col-span-1">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardDescription>Total Claimed Amount</CardDescription>
                <DollarSign className="w-5 h-5 text-primary" />
              </div>
              <CardTitle className="text-3xl font-bold">${totalClaimAmount.toFixed(2)}</CardTitle>
              <div className="mt-4 flex items-center gap-2">
                <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-success transition-all duration-1000"
                    style={{ width: `${totalClaimAmount > 0 ? (approvedAmount / totalClaimAmount) * 100 : 0}%` }}
                  />
                </div>
                <span className="text-[10px] font-bold text-success">
                  {totalClaimAmount > 0 ? ((approvedAmount / totalClaimAmount) * 100).toFixed(0) : 0}% Approved
                </span>
              </div>
            </CardHeader>
          </Card>

          <Card className="border-primary/10 shadow-lg hover-scale transition-all animate-fade-in md:col-span-2">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm font-semibold flex items-center gap-2">
                <Activity className="w-4 h-4 text-primary" />
                AI Risk Distribution
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0 pb-4">
              <ResponsiveContainer width="100%" height={120}>
                <BarChart data={[
                  { name: 'Low', count: claims.filter(c => (c.hybrid_score || 0) <= 0.3).length, fill: '#10B981' },
                  { name: 'Med', count: claims.filter(c => (c.hybrid_score || 0) > 0.3 && (c.hybrid_score || 0) <= 0.6).length, fill: '#F59E0B' },
                  { name: 'High', count: claims.filter(c => (c.hybrid_score || 0) > 0.6).length, fill: '#EF4444' },
                ]}>
                  <XAxis dataKey="name" hide />
                  <Tooltip
                    cursor={{ fill: 'transparent' }}
                    contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.1)' }}
                  />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]} barSize={40} />
                </BarChart>
              </ResponsiveContainer>
              <div className="flex justify-around text-[10px] font-bold uppercase tracking-tighter text-muted-foreground px-4">
                <span className="text-emerald-500">Low Risk</span>
                <span className="text-amber-500">Moderate</span>
                <span className="text-red-500">High Risk</span>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Claims Section */}
        <div className="flex justify-between items-center mb-6 animate-fade-in">
          <div>
            <h2 className="text-2xl font-bold flex items-center gap-2">
              <Activity className="w-6 h-6 text-primary" />
              My Claims
            </h2>
            <p className="text-sm text-muted-foreground mt-1">Manage and track your insurance claims</p>
          </div>
          <Button
            onClick={() => setShowClaimModal(true)}
            className="bg-gradient-to-r from-primary to-primary/80 hover:shadow-lg hover-scale"
          >
            <Plus className="mr-2 h-4 w-4" />
            New Claim
          </Button>
        </div>

        {/* Claims Table */}
        {claims.length === 0 ? (
          <Card className="border-2 border-dashed border-primary/20 shadow-lg animate-fade-in">
            <CardContent className="py-20 text-center">
              <div className="w-24 h-24 rounded-full bg-gradient-to-br from-primary/20 to-primary/5 flex items-center justify-center mx-auto mb-6 animate-float">
                <FileText className="w-12 h-12 text-primary" />
              </div>
              <h3 className="text-2xl font-bold mb-3">No Claims Yet</h3>
              <p className="text-muted-foreground mb-8 max-w-md mx-auto">
                Start your insurance claim journey by submitting your first claim.
              </p>
              <Button
                onClick={() => setShowClaimModal(true)}
                size="lg"
                className="bg-gradient-to-r from-primary to-primary/80 hover:shadow-lg hover-scale"
              >
                <Plus className="mr-2 h-5 w-5" />
                Submit First Claim
              </Button>
            </CardContent>
          </Card>
        ) : (
          <Card className="shadow-lg border-primary/10 animate-fade-in">
            <CardContent className="p-0">
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead className="border-b bg-gradient-to-r from-primary/10 to-primary/5">
                    <tr>
                      <th className="text-left p-4 font-semibold">Policy #</th>
                      <th className="text-left p-4 font-semibold">Type</th>
                      <th className="text-left p-4 font-semibold">AI Risk Score</th>
                      <th className="text-left p-4 font-semibold">Amount</th>
                      <th className="text-left p-4 font-semibold">Status</th>
                      <th className="text-left p-4 font-semibold">Document</th>
                      <th className="text-left p-4 font-semibold">Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {claims.map((claim, index) => (
                      <tr
                        key={claim.id}
                        className="border-b hover:bg-primary/5 cursor-pointer transition-all duration-200 animate-fade-in"
                        style={{ animationDelay: `${index * 0.05}s` }}
                        onClick={() => setSelectedClaim(claim)}
                      >
                        <td className="p-4 font-medium text-primary">{claim.policy_number || "N/A"}</td>
                        <td className="p-4">
                          <Badge variant="outline" className="font-normal">
                            {claim.claim_type || "General"}
                          </Badge>
                        </td>
                        <td className="p-4">
                          <div className="flex flex-col gap-1 min-w-[80px]">
                            <div className="h-1 w-full bg-slate-100 rounded-full overflow-hidden">
                              <div
                                className={`h-full transition-all duration-1000 ${(claim.hybrid_score || 0) > 0.6 ? 'bg-red-500' :
                                  (claim.hybrid_score || 0) > 0.3 ? 'bg-amber-500' : 'bg-emerald-500'
                                  }`}
                                style={{ width: `${(claim.hybrid_score || 0) * 100}%` }}
                              />
                            </div>
                            <span className="text-[9px] font-bold text-slate-500">
                              {((claim.hybrid_score || 0) * 100).toFixed(1)}% {claim.risk_level || ''}
                            </span>
                          </div>
                        </td>
                        <td className="p-4 font-bold">${(Number(claim.claim_amount) || 0).toFixed(2)}</td>
                        <td className="p-4">
                          <Badge variant={getStatusVariant(claim.status)} className="flex items-center gap-1 w-fit hover-scale">
                            {getStatusIcon(claim.status)}
                            {claim.status}
                          </Badge>
                        </td>
                        <td className="p-4">
                          {claim.document_url ? (
                            <Button
                              variant="outline"
                              size="sm"
                              onClick={(e) => { e.stopPropagation(); handleViewDocument(claim.document_url); }}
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
                        <td className="p-4 text-muted-foreground">
                          {claim.created_at ? new Date(claim.created_at).toLocaleDateString() : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        )}
      </main>

      <ClaimSubmissionModal
        open={showClaimModal}
        onClose={() => setShowClaimModal(false)}
        onSuccess={loadUserData}
      />

      {/* Claim Details Modal */}
      {selectedClaim && (
        <Dialog open={!!selectedClaim} onOpenChange={() => setSelectedClaim(null)}>
          <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto bg-white">
            <DialogHeader>
              <DialogTitle className="text-2xl font-bold flex items-center gap-2">
                <FileText className="text-primary" /> Claim Details: {selectedClaim.policy_number || "N/A"}
              </DialogTitle>
              <DialogDescription>
                Full insurance claim analysis and evidence.
              </DialogDescription>
            </DialogHeader>
            <div className="grid md:grid-cols-2 gap-6 py-4">
              <div className="space-y-4">
                <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1">General Information</h3>
                <div className="grid grid-cols-2 gap-2 text-sm">
                  <span className="text-muted-foreground">Status:</span>
                  <Badge variant={getStatusVariant(selectedClaim.status)} className="w-fit">{selectedClaim.status}</Badge>
                  <span className="text-muted-foreground">Type:</span>
                  <span>{selectedClaim.claim_type || "General"}</span>
                  <span className="text-muted-foreground">Amount:</span>
                  <span className="font-bold">${(Number(selectedClaim.claim_amount) || 0).toFixed(2)}</span>
                  <span className="text-muted-foreground">Submitted:</span>
                  <span>{selectedClaim.created_at ? new Date(selectedClaim.created_at).toLocaleString() : "N/A"}</span>
                </div>

                <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1 mt-6">AI Risk Analysis</h3>
                <div className="space-y-3">
                  <div className="p-4 bg-primary/5 rounded-lg border border-primary/10">
                    <div className="flex justify-between items-center mb-2">
                      <span className="text-xs font-bold uppercase">Hybrid Risk Score</span>
                      <Badge variant={(selectedClaim.hybrid_score || 0) > 0.6 ? 'destructive' : 'default'}>
                        {selectedClaim.risk_level || "Low"} Risk
                      </Badge>
                    </div>
                    <div className="text-3xl font-black text-primary">
                      {((selectedClaim.hybrid_score || 0) * 100).toFixed(1)}%
                    </div>
                    <p className="text-[10px] text-muted-foreground mt-1">
                      Combined analysis of claimant profile, vehicle history, and evidence images.
                    </p>
                  </div>
                </div>
              </div>

              <div className="space-y-4">
                <h3 className="font-bold text-sm uppercase text-muted-foreground border-b pb-1">Evidence & History</h3>
                <div className="bg-slate-50 p-4 rounded-lg text-sm space-y-2">
                  <div className="flex justify-between border-b border-gray-100 pb-1">
                    <span className="text-gray-500">Vehicle Make:</span>
                    <span className="font-medium">{(selectedClaim as any).Make || "N/A"}</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-100 pb-1">
                    <span className="text-gray-500">Age of Vehicle:</span>
                    <span className="font-medium">{(selectedClaim as any).AgeOfVehicle || "N/A"}</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-100 pb-1">
                    <span className="text-gray-500">Fault:</span>
                    <span className="font-medium">{(selectedClaim as any).Fault || "N/A"}</span>
                  </div>
                  <div className="flex justify-between border-b border-gray-100 pb-1">
                    <span className="text-gray-500">Accident Area:</span>
                    <span className="font-medium">{(selectedClaim as any).AccidentArea || "N/A"}</span>
                  </div>
                </div>
                {selectedClaim.document_url && (
                  <Button
                    className="w-full gap-2"
                    variant="outline"
                    onClick={() => handleViewDocument(selectedClaim.document_url)}
                  >
                    <FileText className="w-4 h-4" /> View Full Evidence Image
                  </Button>
                )}
              </div>
            </div>
            <DialogFooter>
              <Button onClick={() => setSelectedClaim(null)}>Close</Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}
      {analysisResult && (
        <ClaimAnalysisResult
          tabularScore={analysisResult.tabularScore}
          imageScore={analysisResult.imageScore}
          hybridScore={analysisResult.hybridScore}
          riskLevel={analysisResult.riskLevel}
          message={analysisResult.message}
        />
      )}
    </div>
  );
};

export default UserDashboard;