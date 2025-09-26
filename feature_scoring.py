#meta-özellik skorlaması yani benzerliğe ek marka renk malzeme gibi ürün özelliklerininde
#ne kadar uyuştuğuna bakıyo sayısal bir bonusa çevirir

import re

def norm(s):
    s=(s or "").strip().lower()
    s=s.replace("ı","i").replace("ş","s").replace("ğ","g").replace("ö","o").replace("ü","u").replace("ç","c")
    return re.sub(r"\s+"," ",s)

def eq(a,b): 
    return 1.0 if norm(a)==norm(b) and a!="" and b!="" else 0.0

def color_match(cq, ct):
    if eq(cq, ct): 
        return 1.0
    groups=[{"siyah","black","antrasit","koyu gri"},
            {"beyaz","white","ekru","krem"},
            {"lacivert","navy","koyu mavi"},
            {"kirmizi","red","bordo","maroon"},
            {"yesil","green","haki","olive"},
            {"mavi","blue","turkuaz","cyan"},
            {"pembe","pink","magenta"},
            {"kahverengi","brown","taba","camel","beige","bej"}]
    cq, ct = norm(cq), norm(ct)
    for g in groups:
        if cq in g and ct in g: 
            return 0.7
    return 0.0

def feature_bonus(qm, cm, w_brand=0.08, w_color=0.05, w_material=0.03):
    b  = w_brand  * eq(qm.get("brand"), cm.get("brand"))
    b += w_color  * color_match(qm.get("color"), cm.get("color"))
    b += w_material * max(
        eq(qm.get("outer_material"), cm.get("outer_material")),
        eq(qm.get("inner_material"), cm.get("inner_material"))
    )
    return b
