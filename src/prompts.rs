use crate::engine::Result;
use minijinja::{Environment, UndefinedBehavior, Value};

// 프롬프트 파일을 프로그램 안에 넣어 두고 이름을 꺼내 값을 채운다.
pub struct Prompts {
    env: Environment<'static>,
}

impl Prompts {
    pub fn new() -> Result<Self> {
        let mut env = Environment::new();
        
        // 템플릿에 쓴 변수를 넘기지 않으면 빈 글자가 되지 않고 에러가 나게 한다.
        env.set_undefined_behavior(UndefinedBehavior::Strict);
        env.add_template("extract", include_str!("../prompts/extract.j2"))?;
        env.add_template("critique", include_str!("../prompts/critique.j2"))?;
        env.add_template("refine", include_str!("../prompts/refine.j2"))?;
        Ok(Self { env })
    }

    //name: "extract" | "critique" | "refine", ctx: 채울 값 (context!로 만든 값)
    pub fn render(&self, name: &str, ctx: Value) -> Result<String> {
        Ok(self.env.get_template(name)?.render(ctx)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::context;

    #[test]
    fn fills_variables() {
        let p = Prompts::new().unwrap();
        let out = p
            .render("critique", context! {
                transcript => "내일 3시 회의 확인 부탁",
                recipient_name => "김대리",
                subject => "회의 확인",
                body => "내일 3시 회의 가능하신지요.",
            })
            .unwrap();
        assert!(out.contains("김대리"));
        assert!(out.contains("내일 3시 회의 확인 부탁"));
        assert!(!out.contains("{{"));
    }

    #[test]
    fn if_block_only_after_first_round() {
        let p = Prompts::new().unwrap();
        let ctx = |round: u32| context! {
            recipient_name => "김대리", subject => "s", body => "b", feedback => "f", round => round,
        };
        assert!(!p.render("refine", ctx(1)).unwrap().contains("1번째 보완"));
        assert!(p.render("refine", ctx(2)).unwrap().contains("2번째 보완"));
    }

    #[test]
    fn missing_variable_is_an_error() {
        let p = Prompts::new().unwrap();
        assert!(p.render("critique", context! { transcript => "x" }).is_err());
    }

    #[test]
    fn extract_needs_no_variables() {
        let p = Prompts::new().unwrap();
        assert!(p.render("extract", context! {}).unwrap().contains("recipient_name"));
    }
}