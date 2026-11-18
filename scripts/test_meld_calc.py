from meld_calculator import calculate_meld_3_0

def test_meld_3_0():
    # Case 1: Nữ, suy gan - thận trung bình
    score_f = calculate_meld_3_0(
        bilirubin=2.0, inr=1.5, creatinine=1.5, 
        sodium=130, albumin=2.5, is_female=1
    )
    assert score_f == 24, f"Expected 24, got {score_f}"

    # Case 2: Nam (is_female=0), cùng chỉ số trên
    score_m = calculate_meld_3_0(
        bilirubin=2.0, inr=1.5, creatinine=1.5, 
        sodium=130, albumin=2.5, is_female=0
    )
    assert score_m == 23, f"Expected 23, got {score_m}"

    # Case 3: Chặn trần (Cap at 40)
    score_extreme = calculate_meld_3_0(
        bilirubin=20.0, inr=5.0, creatinine=3.0, 
        sodium=120, albumin=1.5, is_female=1
    )
    assert score_extreme == 40, f"Expected 40, got {score_extreme}"

    # Case 4: Chặn sàn (Floor at 6)
    score_normal = calculate_meld_3_0(
        bilirubin=0.5, inr=0.9, creatinine=0.7, 
        sodium=140, albumin=4.0, is_female=0
    )
    assert score_normal == 6, f"Expected 6, got {score_normal}"

    print("✅ All MELD 3.0 unit tests passed successfully!")

if __name__ == "__main__":
    test_meld_3_0()
